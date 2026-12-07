package com.local.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.FloatBuffer
import kotlin.math.sqrt

/** ArcFace（w600k_r50）：把一张人脸变成 512 维身份向量，换脸模型靠它知道“要换成谁”。 */
class ArcFace(private val env: OrtEnvironment, modelPath: String) {
    private val session = env.createSession(modelPath, Ort.options())
    private val inputName = session.inputNames.first()
    private val size = 112

    /** 返回 512 维向量；normalize=true（默认）时做 L2 归一化，false 时返回模型原始输出（SimSwap 身份转换要用）。 */
    fun embed(frame: Frame, face: DetectedFace, normalize: Boolean = true): FloatArray {
        val aff = Align.estimate(face.kps, Align.ARCFACE_112_V2, size)
        val crop = Align.warp(frame, aff.inverse(), size)
        val chw = Align.toCHW(crop, size)

        val input = OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), longArrayOf(1, 3, size.toLong(), size.toLong()))
        val result = session.run(mapOf(inputName to input))
        try {
            val t = result[0] as OnnxTensor
            val fb = t.floatBuffer
            val emb = FloatArray(fb.remaining())
            fb.get(emb)
            if (!normalize) return emb
            var norm = 0f
            for (v in emb) norm += v * v
            norm = sqrt(norm)
            for (i in emb.indices) emb[i] = emb[i] / norm
            return emb
        } finally {
            result.close()
            input.close()
        }
    }

    fun close() {
        session.close()
    }
}
