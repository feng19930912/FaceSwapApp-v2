package com.local.faceswap

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.sqrt

/**
 * 相似变换（旋转+等比缩放+平移）：
 *   x' = a*x - b*y + tx
 *   y' = b*x + a*y + ty
 */
class Affine(val a: Float, val b: Float, val tx: Float, val ty: Float) {
    fun x(px: Float, py: Float): Float = a * px - b * py + tx
    fun y(px: Float, py: Float): Float = b * px + a * py + ty

    fun inverse(): Affine {
        val det = a * a + b * b
        val ia = a / det
        val ib = -b / det
        return Affine(ia, ib, -(ia * tx - ib * ty), -(ib * tx + ia * ty))
    }
}

object Align {
    // FaceFusion 使用的标准人脸模板（归一化坐标，5 点：左眼、右眼、鼻尖、左嘴角、右嘴角）
    val ARCFACE_112_V2 = floatArrayOf(
        0.34191607f, 0.46157411f,
        0.65653393f, 0.45983393f,
        0.50022500f, 0.64050536f,
        0.37097589f, 0.82469196f,
        0.63151696f, 0.82325089f
    )
    // SimSwap 用的左右对称模板（FaceFusion 的 arcface_112_v1）
    val ARCFACE_112_V1 = floatArrayOf(
        0.35473214f, 0.45658929f,
        0.64526786f, 0.45658929f,
        0.50000000f, 0.61154464f,
        0.37913393f, 0.77687500f,
        0.62086607f, 0.77687500f
    )
    val ARCFACE_128 = floatArrayOf(
        0.36167656f, 0.40387734f,
        0.63696719f, 0.40235469f,
        0.50019687f, 0.56044219f,
        0.38710391f, 0.72160547f,
        0.61507734f, 0.72034453f
    )

    private val EQUAL_WEIGHTS = floatArrayOf(1f, 1f, 1f, 1f, 1f)

    /**
     * 加权最小二乘相似变换：把检测到的 5 个点（原图坐标）对齐到模板（size×size 的裁剪图坐标）。
     * weights 是每个点的权重（默认等权）；权重越大，这个点对对齐的影响越大。
     */
    fun estimate(src: FloatArray, template: FloatArray, size: Int, weights: FloatArray = EQUAL_WEIGHTS): Affine {
        val n = 5
        var wsum = 0f
        var smx = 0f
        var smy = 0f
        var dmx = 0f
        var dmy = 0f
        for (i in 0 until n) {
            val w = weights[i]
            wsum += w
            smx += w * src[2 * i]
            smy += w * src[2 * i + 1]
            dmx += w * template[2 * i] * size
            dmy += w * template[2 * i + 1] * size
        }
        smx /= wsum
        smy /= wsum
        dmx /= wsum
        dmy /= wsum

        var a = 0f
        var b = 0f
        var ss = 0f
        for (i in 0 until n) {
            val w = weights[i]
            val sx = src[2 * i] - smx
            val sy = src[2 * i + 1] - smy
            val dx = template[2 * i] * size - dmx
            val dy = template[2 * i + 1] * size - dmy
            a += w * (dx * sx + dy * sy)
            b += w * (dy * sx - dx * sy)
            ss += w * (sx * sx + sy * sy)
        }
        val norm = sqrt(a * a + b * b)
        val scale = norm / ss
        val ra = scale * (a / norm)
        val rb = scale * (b / norm)
        val tx = dmx - (ra * smx - rb * smy)
        val ty = dmy - (rb * smx + ra * smy)
        return Affine(ra, rb, tx, ty)
    }

    /**
     * 把原图中的人脸扭正裁成 size×size。
     * inv：裁剪图坐标 -> 原图坐标（即 estimate() 结果的 inverse()）。
     * 返回 HWC 排列的 RGB 浮点数（0..255），越界处取边缘像素。
     * 缩小倍数大（特写、高清大脸）时，每个裁剪像素取 n×n 个子采样求平均，避免锯齿和噪点。
     */
    fun warp(frame: Frame, inv: Affine, size: Int): FloatArray {
        val out = FloatArray(size * size * 3)
        val w = frame.width
        val h = frame.height
        val px = frame.px
        val frameStep = sqrt(inv.a * inv.a + inv.b * inv.b) // 裁剪图 1 像素 = 原图多少像素
        val n = ceil(frameStep).toInt().coerceIn(1, 4)
        val inv2 = 1f / (n * n)
        val acc = FloatArray(3)
        var o = 0
        for (v in 0 until size) {
            for (u in 0 until size) {
                acc[0] = 0f
                acc[1] = 0f
                acc[2] = 0f
                for (sy in 0 until n) {
                    for (sx in 0 until n) {
                        val cu = u + (sx + 0.5f) / n - 0.5f
                        val cv = v + (sy + 0.5f) / n - 0.5f
                        addBilinear(px, w, h, inv.x(cu, cv), inv.y(cu, cv), acc)
                    }
                }
                out[o++] = acc[0] * inv2
                out[o++] = acc[1] * inv2
                out[o++] = acc[2] * inv2
            }
        }
        return out
    }

    private fun addBilinear(px: IntArray, w: Int, h: Int, fx: Float, fy: Float, acc: FloatArray) {
        val x0f = floor(fx)
        val y0f = floor(fy)
        val tx = fx - x0f
        val ty = fy - y0f
        val x0 = x0f.toInt()
        val y0 = y0f.toInt()
        val xa = x0.coerceIn(0, w - 1)
        val xb = (x0 + 1).coerceIn(0, w - 1)
        val ya = y0.coerceIn(0, h - 1)
        val yb = (y0 + 1).coerceIn(0, h - 1)
        val p00 = px[ya * w + xa]
        val p10 = px[ya * w + xb]
        val p01 = px[yb * w + xa]
        val p11 = px[yb * w + xb]
        for (ch in 0..2) {
            val shift = 16 - 8 * ch
            val v00 = ((p00 shr shift) and 0xFF).toFloat()
            val v10 = ((p10 shr shift) and 0xFF).toFloat()
            val v01 = ((p01 shr shift) and 0xFF).toFloat()
            val v11 = ((p11 shr shift) and 0xFF).toFloat()
            val top = v00 + (v10 - v00) * tx
            val bot = v01 + (v11 - v01) * tx
            acc[ch] += top + (bot - top) * ty
        }
    }

    /** HWC(0..255) -> CHW，归一化到 [0,1]（InSwapper 用这一种）。 */
    fun toCHW01(hwc: FloatArray, size: Int): FloatArray {
        val plane = size * size
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            for (c in 0..2) {
                out[c * plane + i] = hwc[i * 3 + c] / 255f
            }
        }
        return out
    }

    /** HWC(0..255) -> CHW，按 (像素/255 - mean) / std 归一化（SimSwap 用 ImageNet 均值和标准差）。 */
    fun toCHWMeanStd(hwc: FloatArray, size: Int, mean: FloatArray, std: FloatArray): FloatArray {
        val plane = size * size
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            for (c in 0..2) {
                out[c * plane + i] = (hwc[i * 3 + c] / 255f - mean[c]) / std[c]
            }
        }
        return out
    }

    /** HWC(0..255) -> CHW，归一化到 [-1,1]（ArcFace 与 HyperSwap 都用这一种）。 */
    fun toCHW(hwc: FloatArray, size: Int): FloatArray {
        val plane = size * size
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            for (c in 0..2) {
                out[c * plane + i] = (hwc[i * 3 + c] - 127.5f) / 127.5f
            }
        }
        return out
    }
}
