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
    private val session = Ort.session(env, modelPath, 3)
    private val inputName = session.inputNames.first()
    private val size = 512
    private val outSize = 256

    // CelebAMask-HQ 类别：1 皮肤 2/3 眉 4/5 眼 6 眼镜 10 鼻 11 嘴里面 12 上唇 13 下唇
    private val keep = BooleanArray(19).also { k ->
        for (c in intArrayOf(1, 2, 3, 4, 5, 10, 12, 13)) k[c] = true
    }

    private val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val inv255 = 1f / 255f
    private val invStd = floatArrayOf(1f / 0.229f, 1f / 0.224f, 1f / 0.225f)
    private var outBuf: FloatArray? = null

    // 256 -> 512 放大用的取样表：每个目标坐标对应的左/右源坐标和权重
    private val idx0 = IntArray(size)
    private val idx1 = IntArray(size)
    private val wgt = FloatArray(size)

    init {
        val last = (outSize - 1).toFloat()
        for (i in 0 until size) {
            val f = ((i + 0.5f) * 0.5f - 0.5f).coerceIn(0f, last)
            val a = f.toInt()
            idx0[i] = a
            idx1[i] = if (a + 1 < outSize) a + 1 else a
            wgt[i] = f - a
        }
    }

    /** crop：HWC 排列的 RGB 浮点（0..255），256x256。返回 256*256 的遮罩（1 = 可以换脸），出错返回 null。 */
    fun mask(crop: FloatArray): FloatArray? {
        try {
            val plane = size * size
            val data = FloatArray(3 * plane)
            // 256 -> 512 双线性放大；每个位置的取样点和权重只算一次（表），不用每帧重算
            for (y in 0 until size) {
                val y0 = idx0[y]
                val y1 = idx1[y]
                val wy = wgt[y]
                for (x in 0 until size) {
                    val x0 = idx0[x]
                    val x1 = idx1[x]
                    val wx = wgt[x]
                    val i00 = (y0 * outSize + x0) * 3
                    val i10 = (y0 * outSize + x1) * 3
                    val i01 = (y1 * outSize + x0) * 3
                    val i11 = (y1 * outSize + x1) * 3
                    val o = y * size + x
                    for (c in 0..2) {
                        val top = crop[i00 + c] + (crop[i10 + c] - crop[i00 + c]) * wx
                        val bottom = crop[i01 + c] + (crop[i11 + c] - crop[i01 + c]) * wx
                        val v = top + (bottom - top) * wy
                        data[c * plane + o] = (v * inv255 - mean[c]) * invStd[c]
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
                val total = classes * plane
                if (fb.remaining() < total) return null
                // 一次性整块拷出来（比逐个 get 快得多），缓冲区复用，不每帧分配 20MB
                var buf = outBuf
                if (buf == null || buf.size != total) {
                    buf = FloatArray(total)
                    outBuf = buf
                }
                fb.get(buf, 0, total)
                // 只在 256x256 网格上取样判断类别（512 输出隔一个点取一个），后面还要模糊，不影响效果
                for (y in 0 until outSize) {
                    val row = (2 * y) * size
                    for (x in 0 until outSize) {
                        val i = row + 2 * x
                        var bestV = buf[i]
                        var bestC = 0
                        for (c in 1 until classes) {
                            val v = buf[c * plane + i]
                            if (v > bestV) {
                                bestV = v
                                bestC = c
                            }
                        }
                        binary[y * outSize + x] = if (bestC < keep.size && keep[bestC]) 1f else 0f
                    }
                }
            } finally {
                result.close()
                input.close()
            }

            // FaceFusion：sigma 5（512 下）模糊，再把 0.5~1 拉伸到 0~1。这里是 256，所以 sigma 取 2.5
            // 先把“可以换脸”的区域向外扩一圈（= 保留原画面的洞往里缩），盖住洞边缘残留的原嘴唇/口红
            val grown = if (holeShrink > 0) dilate(binary, outSize, outSize, holeShrink) else binary
            val blurred = gaussianBlur(grown, outSize, outSize, 2.5f)
            for (i in blurred.indices) blurred[i] = (blurred[i].coerceIn(0.5f, 1f) - 0.5f) * 2f
            return blurred
        } catch (e: Throwable) {
            return null
        }
    }

    /** 保留区域往里缩的像素数（256 分辨率下）。越大，嘴里东西边缘越多被换脸盖住。 */
    var holeShrink = 4

    /** 最大值滤波（可分离）：每个点取周围 (2r+1) 范围内的最大值。 */
    private fun dilate(src: FloatArray, w: Int, h: Int, r: Int): FloatArray {
        val tmp = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var m = 0f
                val a = if (x - r < 0) 0 else x - r
                val b = if (x + r > w - 1) w - 1 else x + r
                for (xx in a..b) {
                    val v = src[y * w + xx]
                    if (v > m) m = v
                }
                tmp[y * w + x] = m
            }
        }
        val out = FloatArray(w * h)
        for (y in 0 until h) {
            val a = if (y - r < 0) 0 else y - r
            val b = if (y + r > h - 1) h - 1 else y + r
            for (x in 0 until w) {
                var m = 0f
                for (yy in a..b) {
                    val v = tmp[yy * w + x]
                    if (v > m) m = v
                }
                out[y * w + x] = m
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
