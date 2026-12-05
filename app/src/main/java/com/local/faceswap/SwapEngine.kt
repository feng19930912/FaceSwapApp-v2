package com.local.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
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
    
    // 内存复用，绝不让 GC 触发导致卡顿
    private val size = 128
    private val plane = size * size
    private val pxArray = IntArray(plane)
    private val targetCHW = FloatArray(3 * plane)
    private val swappedCHW = FloatArray(3 * plane) // 用于接收输出
    
    // 使用 DirectBuffer 直接与底层 C++ 交互，零拷贝
    private val targetFb: FloatBuffer = ByteBuffer.allocateDirect(3 * plane * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val sourceFb: FloatBuffer = ByteBuffer.allocateDirect(512 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

    // 预创建 Tensor，只需初始化一次
    private val targetTensor: OnnxTensor
    private val sourceTensor: OnnxTensor
    
    // 特征提取的复用数组
    private val arcPxArray = IntArray(112 * 112)
    private val arcCHW = FloatArray(3 * 112 * 112)
    private val arcOutArr = FloatArray(512) // 用于接收特征输出
    private val arcFb: FloatBuffer = ByteBuffer.allocateDirect(3 * 112 * 112 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val arcTensor: OnnxTensor

    init {
        // 核心：开启加速引擎
        val opt = OrtSession.SessionOptions()
        opt.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        
        // 尝试开启 NNAPI (高通骁龙 NPU 加速)
        try {
            opt.addNnapi()
        } catch (e: Throwable) {
            // 如果失败，自动退回 XNNPACK (CPU 极限加速)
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
        
        // 自动探测输入名
        val swapInputs = swapSession.inputNames.toList()
        swapInputName = swapInputs.firstOrNull { it.contains("target") } ?: swapInputs[1]
        swapSourceName = swapInputs.firstOrNull { it.contains("source") } ?: swapInputs[0]

        // 提前建好 Tensor
        targetTensor = OnnxTensor.createTensor(env, targetFb, longArrayOf(1, 3, size.toLong(), size.toLong()))
        sourceTensor = OnnxTensor.createTensor(env, sourceFb, longArrayOf(1, 512))
        arcTensor = OnnxTensor.createTensor(env, arcFb, longArrayOf(1, 3, 112, 112))
    }

    fun getAvgFaceFeature(bitmaps: List<Bitmap>): FloatArray {
        val sum = FloatArray(512)
        for (bmp in bitmaps) {
            val scaled = Bitmap.createScaledBitmap(bmp, 112, 112, true)
            scaled.getPixels(arcPxArray, 0, 112, 0, 0, 112, 112)
            
            // 快速像素转换
            for (i in 0 until 112 * 112) {
                val p = arcPxArray[i]
                arcCHW[i] = (((p shr 16) and 0xFF) - 127.5f) / 127.5f
                arcCHW[112*112 + i] = (((p shr 8) and 0xFF) - 127.5f) / 127.5f
                arcCHW[2*112*112 + i] = ((p and 0xFF) - 127.5f) / 127.5f
            }
            
            arcFb.clear()
            arcFb.put(arcCHW)
            arcFb.flip()
            
            val result = arcSession.run(mapOf(arcSession.inputNames.first() to arcTensor))
            
            // 🌟 修复点：直接用 Buffer 读，不要强转多维数组
            result[0].floatBuffer.get(arcOutArr)
            
            var norm = 0f
            for (i in 0 until 512) { 
                sum[i] += arcOutArr[i]
                norm += sum[i] * sum[i] 
            }
            norm = sqrt(norm)
            for (i in 0 until 512) sum[i] /= norm
            result.close()
        }
        return sum
    }

    fun swapFrame(targetBmp: Bitmap, sourceEmbedding: FloatArray): Bitmap {
        val cx = targetBmp.width / 2
        val cy = targetBmp.height / 2
        val r = min(cx, cy)
        val left = cx - r; val top = cy - r
        
        // 复用 RectF
        val destRect = RectF(left.toFloat(), top.toFloat(), (cx+r).toFloat(), (cy+r).toFloat())
        
        // 截取
        val cropped = Bitmap.createBitmap(targetBmp, left, top, r*2, r*2)
        val scaled = Bitmap.createScaledBitmap(cropped, size, size, true)
        scaled.getPixels(pxArray, 0, size, 0, 0, size, size)
        
        // 快速预处理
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
        
        val result = swapSession.run(mapOf(swapInputName to targetTensor, swapSourceName to sourceTensor))
        
        // 🌟 修复点：这里也直接用 Buffer 读，解决报错的根源
        result[0].floatBuffer.get(swappedCHW)
        
        for (i in 0 until plane) {
            val rC = (swappedCHW[i].coerceIn(0f, 1f) * 255).toInt()
            val gC = (swappedCHW[plane + i].coerceIn(0f, 1f) * 255).toInt()
            val bC = (swappedCHW[2 * plane + i].coerceIn(0f, 1f) * 255).toInt()
            pxArray[i] = Color.rgb(rC, gC, bC)
        }
        val swappedBmp = Bitmap.createBitmap(pxArray, size, size, Bitmap.Config.ARGB_8888)
        result.close()

        val finalBmp = targetBmp.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(finalBmp)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        val shader = android.graphics.BitmapShader(swappedBmp, android.graphics.Shader.TileMode.CLAMP, android.graphics.Shader.TileMode.CLAMP)
        
        val matrix = android.graphics.Matrix()
        matrix.setRectToRect(RectF(0f, 0f, size.toFloat(), size.toFloat()), destRect, android.graphics.Matrix.ScaleToFit.FILL)
        shader.setLocalMatrix(matrix)
        paint.shader = shader
        
        val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        maskPaint.shader = android.graphics.RadialGradient(
            cx.toFloat(), cy.toFloat(), r.toFloat() * 0.95f,
            intArrayOf(Color.BLACK, Color.BLACK, Color.TRANSPARENT),
            floatArrayOf(0f, 0.7f, 1f),
            android.graphics.Shader.TileMode.CLAMP
        )
        
        canvas.saveLayer(null, null)
        canvas.drawOval(destRect, paint)
        canvas.drawOval(destRect, maskPaint)
        canvas.restore()
        
        return finalBmp
    }
}
