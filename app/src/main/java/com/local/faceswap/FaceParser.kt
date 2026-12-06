package com.local.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.exp

/**
 * BiSeNet 人脸区域分割（FaceFusion 的 "region" 遮罩，bisenet_resnet_18 / 34 都能用）。
 * 把 256x256 的脸部裁剪图分成皮肤、眉、眼、鼻、嘴里面、上下唇、眼镜、头发……19 类。
 * 这里只保留 皮肤/双眉/双眼/鼻子/上下唇 用来换脸；"嘴里面"（食物、牙齿、舌头）、眼镜、头发保留原图，
 * 这样嘴里有东西时换脸不会盖住它。
 * 预处理与 FaceFusion 一致：缩放到 512、RGB、/255、减 ImageNet 均值除标准差、NCHW。
 */
class FaceParser(private val env: OrtEnvironment, modelPath: String) {
    // 线程少一点，免得和换脸推理抢 CPU
    private val session = env.createSession(modelPath, Ort.options(false, 3))
    private val inputName = session.inputNames.first()
    private val size = 512
    private val outSize = 256

    // CelebAMask-HQ 类别：1 皮肤 2/3 眉 4/5 眼 6 眼镜 10 鼻 11 嘴里面 12 上唇 13 下唇
    private val keep = BooleanArray(19).also { k ->
        for (c in intArrayOf(1, 2, 3, 4, 5, 10, 12, 13)) k[c] = true
    }

    private val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val std = floatArrayOf(0.229f, 0.224f, 0.225f)

    /** crop：HWC 排列的 RGB 浮点（0..255），256x256。返回 256*256 的遮罩（1 = 可以换脸），出错返回 null。 */
    fun mask(crop: FloatArray): FloatArray? {
        try {
            val plane = size * size
            val data = FloatArray(3 * plane)
            val last = (outSize - 1).toFloat()
            for (y in 0 until size) {
                val fy = ((y + 0.5f) * 0.5f - 0.5f).coerceIn(0f, last)
                val y0 = fy.toInt()
                val y1 = if (y0 + 1 < outSize) y0 + 1 else y0
                val wy = fy - y0
                for (x in 0 until size) {
                    val fx = ((x + 0.5f) * 0.5f - 0.5f).coerceIn(0f, last)
                    val x0 = fx.toInt()
                    val x1 = if (x0 + 1 < outSize) x0 + 1 else x0
                    val wx = fx - x0
                    val i00 = (y0 * outSize + x0) * 3
                    val i10 = (y0 * outSize + x1) * 3
                    val i01 = (y1 * outSize + x0) * 3
                    val i11 = (y1 * outSize + x1) * 3
                    val o = y * size + x
                    for (c in 0..2) {
                        val top = crop[i00 + c] + (crop[i10 + c] - crop[i00 + c]) * wx
                        val bottom = crop[i01 + c] + (crop[i11 + c] - crop[i01 + c]) * wx
                        val v = top + (bottom - top) * wy
                        data[c * plane + o] = (v / 255f - mean[c]) / std[c]
                    }
                }
            }

            val input = OnnxTensor.createTensor(env, FloatBuffer.wrap(data), longArrayOf(1, 3, size.toLong(), size.toLong()))
            val result = session.run(mapOf(inputName to input))
            val binary = FloatArray(outSize * outSize)
            try {
                val t = result[0] as OnnxTensor
                val shape = t.info.shape
                if (shape.size != 4) return null
                val classes = shape[1].toInt()
                val h = shape[2].toInt()
                val w = shape[3].toInt()
                if (h != size || w != size || classes < 14) return null
                val fb = t.floatBuffer
                val best = FloatArray(plane) { -1e30f }
                val cls = IntArray(plane)
                for (c in 0 until classes) {
                    val base = c * plane
                    for (i in 0 until plane) {
                        val v = fb.get(base + i)
                        if (v > best[i]) {
                            best[i] = v
                            cls[i] = c
                        }
                    }
                }
                // 512 -> 256：2x2 平均，保留一点软边
                for (y in 0 until outSize) {
                    for (x in 0 until outSize) {
                        val i = (2 * y) * size + 2 * x
                        var n = 0
                        if (cls[i] < keep.size && keep[cls[i]]) n++
                        if (cls[i + 1] < keep.size && keep[cls[i + 1]]) n++
                        if (cls[i + size] < keep.size && keep[cls[i + size]]) n++
                        if (cls[i + size + 1] < keep.size && keep[cls[i + size + 1]]) n++
                        binary[y * outSize + x] = n / 4f
                    }
                }
            } finally {
                result.close()
                input.close()
            }

            // FaceFusion：sigma 5（512 下）模糊，再把 0.5~1 拉伸到 0~1。这里是 256，所以 sigma 取 2.5
            val blurred = gaussianBlur(binary, outSize, outSize, 2.5f)
            for (i in blurred.indices) blurred[i] = (blurred[i].coerceIn(0.5f, 1f) - 0.5f) * 2f
            return blurred
        } catch (e: Throwable) {
            return null
        }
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
