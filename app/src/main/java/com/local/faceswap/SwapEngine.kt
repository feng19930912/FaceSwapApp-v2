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
        val opt = OrtSession.SessionOptions()
        opt.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)

        try {
            opt.addNnapi()
        } catch (e: Throwable) {
            try {
                opt.addXnnpack(mapOf("intra_op_num_threads" to "4"))
            } catch (e2: Throwable) {
                opt.setIntraOpNumThreads(4)
            }
        }

        val arcFile = File("$modelDir/w600k_r50.onnx")
        arcSession = env.createSession(arcFile.absolutePath, opt)

        val swapFile = File(modelDir).listFiles { _, name -> name.endsWith(".onnx") }
            ?.firstOrNull { !it.name.contains("det_10g") && !it.name.contains("w600k") }
            ?: throw Exception("找不到换脸模型")

        swapSession = env.createSession(swapFile.absolutePath, opt)

        // 建议 3：防御性检查输入名和数量
        val swapInputs = swapSession.inputNames.toList()
        if (swapInputs.size < 2) throw Exception("换脸模型输入数量不足，无法识别 source 和 target")
        swapInputName = swapInputs.firstOrNull { it.contains("target", ignoreCase = true) } ?: swapInputs[1]
        swapSourceName = swapInputs.firstOrNull { it.contains("source", ignoreCase = true) } ?: swapInputs[0]

        targetTensor = OnnxTensor.createTensor(env, targetFb, longArrayOf(1, 3, size.toLong(), size.toLong()))
        sourceTensor = OnnxTensor.createTensor(env, sourceFb, longArrayOf(1, 512))
        arcTensor = OnnxTensor.createTensor(env, arcFb, longArrayOf(1, 3, 112, 112))
    }

    fun getAvgFaceFeature(bitmaps: List<Bitmap>): FloatArray {
        require(bitmaps.isNotEmpty()) { "至少需要一张人脸图片" }
        val sum = FloatArray(512)

        for (bmp in bitmaps) {
            val scaled = Bitmap.createScaledBitmap(bmp, 112, 112, true)
            scaled.getPixels(arcPxArray, 0, 112, 0, 0, 112, 112)

            for (i in 0 until 112 * 112) {
                val p = arcPxArray[i]
                // 建议 2：ArcFace 标准归一化约定 [-1, 1]
                arcCHW[i] = (((p shr 16) and 0xFF) - 127.5f) / 127.5f
                arcCHW[112 * 112 + i] = (((p shr 8) and 0xFF) - 127.5f) / 127.5f
                arcCHW[2 * 112 * 112 + i] = ((p and 0xFF) - 127.5f) / 127.5f
            }

            arcFb.clear()
            arcFb.put(arcCHW)
            arcFb.flip()

            val result = arcSession.run(mapOf(arcSession.inputNames.first() to arcTensor))
            try {
                val output = result[0] as? OnnxTensor ?: error("ArcFace 输出不是 OnnxTensor")
                val outBuf = output.floatBuffer
                outBuf.rewind()
                // 建议 1：输出长度检查
                require(outBuf.remaining() >= 512) { "ArcFace 输出长度不足 512" }
                outBuf.get(arcOutArr, 0, 512)

                for (i in 0 until 512) {
                    sum[i] += arcOutArr[i]
                }
            } finally {
                result.close()
            }
        }

        // 累加完毕后统一归一化
        var normSquared = 0f
        for (value in sum) normSquared += value * value
        val norm = sqrt(normSquared)
        if (norm > 0f) {
            for (i in sum.indices) sum[i] /= norm
        }
        return sum
    }

    fun swapFrame(targetBmp: Bitmap, sourceEmbedding: FloatArray): Bitmap {
        require(sourceEmbedding.size == 512) { "特征向量长度必须为 512" }
        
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
            // InSwapper 目标图像输入通常是 [0, 1]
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

        val result = swapSession.run(mapOf(swapInputName to targetTensor, swapSourceName to sourceTensor))
        try {
            val output = result[0] as? OnnxTensor ?: error("换脸模型输出不是 OnnxTensor")
            val outBuf = output.floatBuffer
            outBuf.rewind()
            require(outBuf.remaining() >= 3 * plane) { "换脸输出长度不足" }
            outBuf.get(swappedCHW, 0, 3 * plane)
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

        // 补充：色彩迁移（极其重要！不做这一步脸会像戴了面具一样白或者发灰）
        applyColorTransfer(swappedBmp, scaled)

        // 完美融合遮罩（PorterDuff.Mode.DST_IN）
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

        return finalBmp
    }

    // 极简版的色彩迁移：计算原图的 RGB 均值，然后偏移新脸的颜色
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
