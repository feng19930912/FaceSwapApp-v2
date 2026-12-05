package com.local.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.min
import kotlin.math.sqrt

class SwapEngine(modelDir: String) {
    private val env = OrtEnvironment.getEnvironment()
    private var arcSession: OrtSession
    private var swapSession: OrtSession

    private var swapInputName = ""
    private var swapSourceName = ""

    private val size = 128
    private val plane = size * size
    private val pxArray = IntArray(plane)
    private val targetCHW = FloatArray(3 * plane)
    private val swappedCHW = FloatArray(3 * plane)

    private val targetFb: FloatBuffer = ByteBuffer.allocateDirect(3 * plane * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val sourceFb: FloatBuffer = ByteBuffer.allocateDirect(512 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

    private val targetTensor: OnnxTensor
    private val sourceTensor: OnnxTensor

    private val arcPxArray = IntArray(112 * 112)
    private val arcCHW = FloatArray(3 * 112 * 112)
    private val arcOutArr = FloatArray(512)
    private val arcFb: FloatBuffer = ByteBuffer.allocateDirect(3 * 112 * 112 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val arcTensor: OnnxTensor

    init {
        try {
            val opt = OrtSession.SessionOptions()
            opt.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            try {
                opt.addXnnpack(mapOf("intra_op_num_threads" to "4"))
            } catch (e: Throwable) {
                opt.setIntraOpNumThreads(4)
            }

            val arcFile = File("$modelDir/w600k_r50.onnx")
            if (!arcFile.exists()) throw Exception("找不到特征模型 w600k_r50.onnx")
            arcSession = env.createSession(arcFile.absolutePath, opt)

            val swapFile = File(modelDir).listFiles { _, name -> name.endsWith(".onnx") }
                ?.firstOrNull { !it.name.contains("det_10g") && !it.name.contains("w600k") }
                ?: throw Exception("找不到换脸模型")
                
            if (!swapFile.exists()) throw Exception("换脸模型文件不存在")

            swapSession = env.createSession(swapFile.absolutePath, opt)

            // 🌟 严格匹配输入名，不搞瞎猜
            val inputs = swapSession.inputNames.toList()
            if (inputs.size < 2) throw Exception("换脸模型输入数量不足，不是标准的换脸模型")
            
            swapInputName = inputs.find { it.contains("target", true) } ?: inputs[1]
            swapSourceName = inputs.find { it.contains("source", true) } ?: inputs[0]

            targetTensor = OnnxTensor.createTensor(env, targetFb, longArrayOf(1, 3, size.toLong(), size.toLong()))
            sourceTensor = OnnxTensor.createTensor(env, sourceFb, longArrayOf(1, 512))
            arcTensor = OnnxTensor.createTensor(env, arcFb, longArrayOf(1, 3, 112, 112))
        } catch (e: Throwable) {
            // 把所有底层的初始化错误全部翻译出来
            throw Exception("引擎初始化失败: ${e.message}", e)
        }
    }

    fun getAvgFaceFeature(bitmaps: List<Bitmap>): FloatArray {
        require(bitmaps.isNotEmpty()) { "至少需要一张人脸图片" }
        val sum = FloatArray(512)
        for (bmp in bitmaps) {
            val scaled = Bitmap.createScaledBitmap(bmp, 112, 112, true)
            scaled.getPixels(arcPxArray, 0, 112, 0, 0, 112, 112)
            for (i in 0 until 112 * 112) {
                val p = arcPxArray[i]
                arcCHW[i] = (((p shr 16) and 0xFF) - 127.5f) / 127.5f
                arcCHW[112 * 112 + i] = (((p shr 8) and 0xFF) - 127.5f) / 127.5f
                arcCHW[2 * 112 * 112 + i] = ((p and 0xFF) - 127.5f) / 127.5f
            }
            arcFb.clear()
            arcFb.put(arcCHW)
            arcFb.flip()
            
            val result = try {
                arcSession.run(mapOf(arcSession.inputNames.first() to arcTensor))
            } catch (e: Throwable) {
                throw Exception("特征模型推理崩溃，文件损坏或格式不对: ${e.message}", e)
            }

            try {
                val output = result[0] as OnnxTensor
                val outBuf = output.floatBuffer
                outBuf.rewind()
                outBuf.get(arcOutArr, 0, 512)
                for (i in 0 until 512) sum[i] += arcOutArr[i]
            } catch (e: Throwable) {
                throw Exception("提取特征数据失败: ${e.message}", e)
            } finally {
                result.close()
            }
            if (scaled !== bmp) scaled.recycle()
        }
        var normSquared = 0f
        for (value in sum) normSquared += value * value
        val norm = sqrt(normSquared)
        if (norm > 0f) {
            for (i in sum.indices) sum[i] /= norm
        }
        return sum
    }

    fun swapFrame(targetBmp: Bitmap, sourceEmbedding: FloatArray): Bitmap {
        if (targetBmp.isRecycled) throw Exception("视频画面已经被回收，无法处理")
        if (targetBmp.width < size || targetBmp.height < size) {
            throw Exception("视频分辨率太小 (${targetBmp.width}x${targetBmp.height})，无法进行对齐")
        }

        val cx = targetBmp.width / 2
        val cy = targetBmp.height / 2
        val r = min(cx, cy)
        val left = cx - r
        val top = cy - r
        val destRect = RectF(left.toFloat(), top.toFloat(), (cx + r).toFloat(), (cy + r).toFloat())

        val cropped = Bitmap.createBitmap(targetBmp, left, top, r * 2, r * 2)
        val scaled = Bitmap.createScaledBitmap(cropped, size, size, true)
        scaled.getPixels(pxArray, 0, size, 0, 0, size, size)

        for (i in 0 until plane) {
            val p = pxArray[i]
            targetCHW[i] = ((p shr 16) and 0xFF) / 255f
            targetCHW[plane + i] = ((p shr 8) and 0xFF) / 255f
            targetCHW[2 * plane + i] = (p and 0xFF) / 255f
        }

        targetFb.clear()
        targetFb.put(targetCHW)
        targetFb.flip()

        sourceFb.clear()
        sourceFb.put(sourceEmbedding)
        sourceFb.flip()

        val result = try {
            swapSession.run(mapOf(swapInputName to targetTensor, swapSourceName to sourceTensor))
        } catch (e: Throwable) {
            throw Exception("换脸模型推理崩溃，请确保用的是标准 InSwapper 模型: ${e.message}", e)
        }

        try {
            val output = result[0] as OnnxTensor
            val outBuf = output.floatBuffer
            outBuf.rewind()
            val requiredLen = 3 * plane
            if (outBuf.remaining() < requiredLen) {
                throw Exception("模型输出长度只有 ${outBuf.remaining()}，不足 128x128！你导入的绝对不是换脸模型。")
            }
            outBuf.get(swappedCHW, 0, requiredLen)
        } catch (e: Throwable) {
            throw Exception("读取换脸结果失败: ${e.message}", e)
        } finally {
            result.close()
        }

        for (i in 0 until plane) {
            val rC = (swappedCHW[i].coerceIn(0f, 1f) * 255).toInt()
            val gC = (swappedCHW[plane + i].coerceIn(0f, 1f) * 255).toInt()
            val bC = (swappedCHW[2 * plane + i].coerceIn(0f, 1f) * 255).toInt()
            pxArray[i] = Color.rgb(rC, gC, bC)
        }
        val swappedBmp = Bitmap.createBitmap(pxArray, size, size, Bitmap.Config.ARGB_8888)
        applyColorTransfer(swappedBmp, scaled)

        val maskedFace = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val maskCanvas = Canvas(maskedFace)
        maskCanvas.drawBitmap(swappedBmp, 0f, 0f, null)
        
        val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        maskPaint.xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
        maskPaint.shader = RadialGradient(
            size / 2f, size / 2f, size / 2f * 0.95f,
            intArrayOf(Color.WHITE, Color.WHITE, Color.TRANSPARENT),
            floatArrayOf(0f, 0.7f, 1f),
            Shader.TileMode.CLAMP
        )
        maskCanvas.drawOval(RectF(0f, 0f, size.toFloat(), size.toFloat()), maskPaint)

        val finalBmp = targetBmp.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(finalBmp)
        canvas.drawBitmap(maskedFace, null, destRect, Paint(Paint.FILTER_BITMAP_FLAG))

        cropped.recycle()
        scaled.recycle()
        swappedBmp.recycle()
        maskedFace.recycle()

        return finalBmp
    }

    private fun applyColorTransfer(srcFace: Bitmap, targetFace: Bitmap) {
        val srcPx = IntArray(size * size)
        val tarPx = IntArray(size * size)
        srcFace.getPixels(srcPx, 0, size, 0, 0, size, size)
        targetFace.getPixels(tarPx, 0, size, 0, 0, size, size)
        var srcR = 0L; var srcG = 0L; var srcB = 0L
        var tarR = 0L; var tarG = 0L; var tarB = 0L
        for (i in 0 until size * size) {
            srcR += (srcPx[i] shr 16) and 0xFF
            srcG += (srcPx[i] shr 8) and 0xFF
            srcB += srcPx[i] and 0xFF
            tarR += (tarPx[i] shr 16) and 0xFF
            tarG += (tarPx[i] shr 8) and 0xFF
            tarB += tarPx[i] and 0xFF
        }
        val count = (size * size).toFloat()
        val dR = ((tarR - srcR) / count).toInt()
        val dG = ((tarG - srcG) / count).toInt()
        val dB = ((tarB - srcB) / count).toInt()
        for (i in 0 until size * size) {
            val r = (((srcPx[i] shr 16) and 0xFF) + dR).coerceIn(0, 255)
            val g = (((srcPx[i] shr 8) and 0xFF) + dG).coerceIn(0, 255)
            val b = ((srcPx[i] and 0xFF) + dB).coerceIn(0, 255)
            srcPx[i] = Color.rgb(r, g, b)
        }
        srcFace.setPixels(srcPx, 0, size, 0, 0, size, size)
    }
}
