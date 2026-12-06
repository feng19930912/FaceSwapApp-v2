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
    val ARCFACE_112_V2 = floatArrayOf(
        0.34191607f, 0.46157411f,
        0.65653393f, 0.45983393f,
        0.50022500f, 0.64050536f,
        0.37097589f, 0.82469196f,
        0.63151696f, 0.82325089f
    )
    val ARCFACE_128 = floatArrayOf(
        0.36167656f, 0.40387734f,
        0.63696719f, 0.40235469f,
        0.50019687f, 0.56044219f,
        0.38710391f, 0.72160547f,
        0.61507734f, 0.72034453f
    )

    /** 加权最小二乘相似变换：把检测到的 5 个点对齐到模板。 */
    fun estimate(src: FloatArray, template: FloatArray, size: Int, weights: FloatArray = FloatArray(5) { 1f }): Affine {
        val n = 5
        var smx = 0f
        var smy = 0f
        var dmx = 0f
        var dmy = 0f
        var sw = 0f
        for (i in 0 until n) {
            val w = weights[i]
            sw += w
            smx += w * src[2 * i]
            smy += w * src[2 * i + 1]
            dmx += w * template[2 * i] * size
            dmy += w * template[2 * i + 1] * size
        }
        smx /= sw
        smy /= sw
        dmx /= sw
        dmy /= sw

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

    fun warp(frame: Frame, inv: Affine, size: Int): FloatArray {
        val out = FloatArray(size * size * 3)
        val w = frame.width
        val h = frame.height
        val px = frame.px
        val frameStep = sqrt(inv.a * inv.a + inv.b * inv.b)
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

    fun toCHW01(hwc: FloatArray, size: Int): FloatArray {
        val plane = size * size
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            for (c in 0..2) out[c * plane + i] = hwc[i * 3 + c] / 255f
        }
        return out
    }

    fun toCHW(hwc: FloatArray, size: Int): FloatArray {
        val plane = size * size
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            for (c in 0..2) out[c * plane + i] = (hwc[i * 3 + c] - 127.5f) / 127.5f
        }
        return out
    }
}
