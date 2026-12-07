package com.local.faceswap

import android.graphics.Bitmap
import ai.onnxruntime.OrtEnvironment

class FaceSwapEngine(
    private val models: ModelFiles,
    useNnapi: Boolean = false
) {
    private val env = OrtEnvironment.getEnvironment()
    private val detector = FaceDetector(env, models.detPath)
    private val recognizer = FaceRecognizer(env, models.recPath)
    private val swapper = FaceSwapper(env, models.swapperPath, useNnapi, SwapModels.DEFAULT)
    private val occluder = if (models.hasOccluder) FaceOccluder(env, "") else null
    private val regionParser = if (models.hasParser) FaceParser(env, "") else null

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
        return "平均每次：换脸推理 ${swapper.inferNs / c / 1_000_000}ms"
    }

    fun buildSource(bitmaps: List<Bitmap>): SourceIdentity {
        val embeddings = ArrayList<FloatArray>()
        for (bmp in bitmaps) {
            val faces = detector.detect(bmp)
            if (faces.isNotEmpty()) {
                val emb = recognizer.embedding(bmp, faces[0])
                embeddings.add(emb)
            }
        }
        if (embeddings.isEmpty()) {
            throw IllegalStateException("没有在人权照片中检测到人脸")
        }
        return SourceIdentity(embeddings, bitmaps.size)
    }

    fun swap(image: Bitmap, identity: SourceIdentity, forceAllFaces: Boolean): SwapResult {
        val faces = detector.detect(image)
        val outPixels = IntArray(image.width * image.height)
        val w = image.width
        val h = image.height
        image.getPixels(outPixels, 0, w, 0, 0, w, h)

        var count = 0
        if (faces.isNotEmpty()) {
            val face = faces[0]
            val emb = identity.embeddings[0]
            val frame = Frame(image)
            swapper.swapFace(frame, outPixels, face, emb)
            count++
        }
        val resultBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        resultBmp.setPixels(outPixels, 0, w, 0, 0, w, h)
        return SwapResult(resultBmp, count)
    }

    fun close() {
        detector.close()
        recognizer.close()
        swapper.close()
        occluder?.close()
        regionParser?.close()
    }
}

class SourceIdentity(val embeddings: List<FloatArray>, val photosTotal: Int) {
    val photosUsed: Int get() = embeddings.size
}

class SwapResult(val bitmap: Bitmap, val facesSwapped: Int)
