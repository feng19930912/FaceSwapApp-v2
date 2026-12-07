package com.local.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.FloatBuffer
import kotlin.math.sqrt

/**
 * FaceFusion 的做法：SimSwap 自己的身份向量和 w600k_r50 不是同一个空间，
 * 先用 w600k_r50 算出身份向量，再过这个 21MB 的小模型转成 SimSwap 能用的向量。
 */
class EmbeddingConverter(private val env: OrtEnvironment, modelPath: String) {
    private val session = env.createSession(modelPath, Ort.options(false, 2))
    private val inputName = session.inputNames.first()

    /** raw：w600k_r50 输出的原始（没做归一化的）512 维向量。返回 L2 归一化后的转换结果。 */
    fun convert(raw: FloatArray): FloatArray {
        val input = OnnxTensor.createTensor(env, FloatBuffer.wrap(raw), longArrayOf(1, 512))
        val result = session.run(mapOf(inputName to input))
        try {
            val fb = (result[0] as OnnxTensor).floatBuffer
            val out = FloatArray(fb.remaining())
            fb.get(out)
            var norm = 0f
            for (v in out) norm += v * v
            norm = sqrt(norm)
            if (norm > 0f) for (i in out.indices) out[i] = out[i] / norm
            return out
        } finally {
            result.close()
            input.close()
        }
    }

    fun close() {
        session.close()
    }
}
