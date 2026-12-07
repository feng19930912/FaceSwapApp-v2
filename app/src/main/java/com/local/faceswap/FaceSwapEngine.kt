package com.local.faceswap

import android.graphics.Bitmap
import ai.onnxruntime.OrtEnvironment
import java.util.concurrent.ConcurrentHashMap

class FaceSwapEngine(
    private val models: ModelFiles,
    useNnapi: Boolean = false
) {
    private val env = OrtEnvironment.getEnvironment()
    
    // 初始化各个底层模型推理器
    private val detector = FaceDetector(env, models.detPath, useNnapi)
    private val recognizer = FaceRecognizer(env, models.recPath, useNnapi)
    private val swapper = FaceSwapper(env, models.swapperPath, useNnapi, SwapModels.DEFAULT)
    private val occluder = if (models.hasOccluder) FaceOccluder(env, "", useNnapi) else null
    private val regionParser = if (models.hasParser) FaceParser(env, "", useNnapi) else null

    val hasParser: Boolean get() = models.hasParser
    val hasOccluder: Boolean get() = models.hasOccluder

    init {
        swapper.occluder = occluder
        swapper.regionParser = regionParser
    }

    fun setOcclusion(enabled: Boolean) {
        swapper.occlusionEnabled = enabled
    }

    var strictMode = false
    var preciseLandmarks = true
    var refineEvery = 6
    var adaptiveRefine = true
    var fullDetectEvery = 8
    var temporalSmooth = true
    var swapEvery = 2

    fun resetTiming() {
        swapper.warpNs = 0L
        swapper.inferNs = 0L
        swapper.pasteNs = 0L
        swapper.occNs = 0L
        swapper.calls = 0
    }

    fun timingSummary(): String {
        val c = swapper.calls.coerceAtLeast(1)
        return "平均耗时：对齐 ${swapper.warpNs / c / 1_000_000}ms | 推理 ${swapper.inferNs / c / 1_000_000}ms | 融合 ${swapper.pasteNs / c / 1_000_000}ms"
    }

    /**
     * 构建目标人物特征库（从多张源照片中提取平均特征或多张特征）
     */
    fun buildSource(bitmaps: List<Bitmap>): SourceIdentity {
        val embeddings = ArrayList<FloatArray>()
        for (bmp in bitmaps) {
            val frame = Frame(bmp)
            val faces = detector.detect(frame)
            if (faces.isNotEmpty()) {
                val emb = recognizer.embedding(frame, faces[0])
                embeddings.add(emb)
            }
        }
        if (embeddings.isEmpty()) {
            throw IllegalStateException("没有在所选的人脸照片中检测到有效人脸，请更换清晰正脸照片")
        }
        return SourceIdentity(embeddings, bitmaps.size)
    }

    /**
     * 单张图片换脸核心方法
     */
    fun swap(image: Bitmap, identity: SourceIdentity, forceAllFaces: Boolean): SwapResult {
        val frame = Frame(image)
        val faces = detector.detect(frame)
        val outPixels = IntArray(image.width * image.height)
        val w = image.width
        val h = image.height
        image.getPixels(outPixels, 0, w, 0, 0, w, h)

        var count = 0
        if (faces.isNotEmpty()) {
            // 默认取第一张脸或匹配的脸进行替换
            val face = faces[0]
            val emb = identity.embeddings[0] // 可扩展为多特征融合
            
            // 执行换脸
            swapper.swapFace(frame, outPixels, face, emb)
            count++
        }

        val resultBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        resultBmp.setPixels(outPixels, 0, w, 0, 0, w, h)
        return SwapResult(resultBmp, count)
    }

    /**
     * 释放所有模型占用的 Native 内存
     */
    fun close() {
        try {
            detector.close()
            recognizer.close()
            swapper.close()
            occluder?.close()
            regionParser?.close()
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }
}

class SourceIdentity(val embeddings: List<FloatArray>, val photosTotal: Int) {
    val photosUsed: Int get() = embeddings.size
}

class SwapResult(val bitmap: Bitmap, val facesSwapped: Int)
