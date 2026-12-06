package com.local.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.exp

/**
 * XSeg 遮挡分割：在目标脸的 256x256 裁剪图上找出被手、眼镜、话筒等挡住的区域。
 * 输出 0..1 的遮罩，1 = 可以换脸，0 = 被遮挡，保留原图。
 * 做法与 FaceFusion 一致：输入 NHWC、BGR、/255；输出做 sigma=5 的高斯模糊，再把 0.5~1 拉伸到 0~1。
 */
class FaceOccluder(private val env: OrtEnvironment, modelPath: String) {
    private val session = env.createSession(modelPath, Ort.options())
    private val inputName = session.inputNames.first()
    private val size = 256

    /** crop：HWC 排列的 RGB 浮点（0..255），256x256。返回 size*size 的遮罩。 */
    fun mask(crop: FloatArray): FloatArray {
        val plane = size * size
        val data = FloatArray(plane * 3)
        for (i in 0 until plane) {
            data[i * 3] = crop[i * 3 + 2] / 255f
            data[i * 3 + 1] = crop[i * 3 + 1] / 255f
            data[i * 3 + 2] = crop[i * 3] / 255f
        }
        val input = OnnxTensor.createTensor(env, FloatBuffer.wrap(data), longArrayOf(1, size.toLong(), size.toLong(), 3))
        val raw = FloatArray(plane)
        val result = session.run(mapOf(inputName to input))
        try {
            val t = result[0] as OnnxTensor
            val fb = t.floatBuffer
            if (fb.remaining() < plane) throw IllegalStateException("遮挡模型输出尺寸异常")
            fb.get(raw, 0, plane)
        } finally {
            result.close()
            input.close()
        }
        for (i in raw.indices) raw[i] = raw[i].coerceIn(0f, 1f)

        // 半分辨率模糊：256 → 128 平均下采样，sigma 5 对应 2.5，再双线性放回 256。
        // 遮罩本来就是软的，结果和全分辨率几乎一致，但计算量约为 1/4 × 半径减半。
        val half = size / 2
        val small = FloatArray(half * half)
        for (y in 0 until half) {
            for (x in 0 until half) {
                val i = (2 * y) * size + 2 * x
                small[y * half + x] = (raw[i] + raw[i + 1] + raw[i + size] + raw[i + size + 1]) * 0.25f
            }
        }
        val sb = gaussianBlur(small, half, half, 2.5f)
        val out = FloatArray(plane)
        for (y in 0 until size) {
            val fy = ((y + 0.5f) * 0.5f - 0.5f).coerceIn(0f, (half - 1).toFloat())
            val y0 = fy.toInt()
            val y1 = if (y0 + 1 < half) y0 + 1 else y0
            val wy = fy - y0
            for (x in 0 until size) {
                val fx = ((x + 0.5f) * 0.5f - 0.5f).coerceIn(0f, (half - 1).toFloat())
                val x0 = fx.toInt()
                val x1 = if (x0 + 1 < half) x0 + 1 else x0
                val wx = fx - x0
                val top = sb[y0 * half + x0] * (1 - wx) + sb[y0 * half + x1] * wx
                val bot = sb[y1 * half + x0] * (1 - wx) + sb[y1 * half + x1] * wx
                val v = top * (1 - wy) + bot * wy
                out[y * size + x] = (v.coerceIn(0.5f, 1f) - 0.5f) * 2f
            }
        }
        return out
    }

    private fun gaussianBlur(src: FloatArray, w: Int, h: Int, sigma: Float): FloatArray {
        val r = ceil(sigma * 3).toInt()
        val k = FloatArray(2 * r + 1)
        var sum = 0f
        for (i in -r..r) {
            k[i + r] = exp(-(i * i) / (2f * sigma * sigma))
            sum += k[i + r]
        }
        for (i in k.indices) k[i] = k[i] / sum

        val tmp = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var acc = 0f
                for (i in -r..r) {
                    val xx = (x + i).coerceIn(0, w - 1)
                    acc += src[y * w + xx] * k[i + r]
                }
                tmp[y * w + x] = acc
            }
        }
        val out = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var acc = 0f
                for (i in -r..r) {
                    val yy = (y + i).coerceIn(0, h - 1)
                    acc += tmp[yy * w + x] * k[i + r]
                }
                out[y * w + x] = acc
            }
        }
        return out
    }

    fun close() {
        session.close()
    }
}
