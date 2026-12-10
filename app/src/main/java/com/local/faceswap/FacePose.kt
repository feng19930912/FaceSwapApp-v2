package com.local.faceswap

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * 用 5 个关键点粗略判断脸的朝向和质量，用来在“明显会崩”的帧上少换或不换。
 * 这些阈值是经验值，没有在你的素材上实测过，需要根据崩脸的实际情况再调。
 */
object FacePose {
    // 鼻尖相对两眼中点的横向偏移 / 眼距。正脸约 0；越侧越大。
    private const val YAW_FULL = 0.45f
    private const val YAW_ZERO = 0.70f

    // 鼻尖在“眼到嘴”之间的位置比例，正脸约 0.49；偏离越多说明低头/仰头越厉害。
    private const val PITCH_NORMAL = 0.49f
    private const val PITCH_FULL = 0.22f
    private const val PITCH_ZERO = 0.40f

    // 检测置信度
    private const val SCORE_FULL = 0.70f
    private const val SCORE_ZERO = 0.45f

    // 宽松模式（默认）：只在接近纯侧脸、大幅低头/仰头时才渐隐，其余角度都照换，
    // 尽量不出现“人没怎么动脸却变回原脸”。
    private const val YAW_FULL_L = 0.62f
    private const val YAW_ZERO_L = 1.00f
    private const val PITCH_FULL_L = 0.30f
    private const val PITCH_ZERO_L = 0.58f
    private const val SCORE_FULL_L = 0.60f
    private const val SCORE_ZERO_L = 0.35f

    fun center(k: FloatArray): FloatArray {
        var cx = 0f
        var cy = 0f
        for (i in 0 until 5) {
            cx += k[2 * i]
            cy += k[2 * i + 1]
        }
        return floatArrayOf(cx / 5f, cy / 5f)
    }

    fun eyeDist(k: FloatArray): Float {
        val dx = k[2] - k[0]
        val dy = k[3] - k[1]
        return sqrt(dx * dx + dy * dy)
    }

    /** 脸的大致半径（用来给多张脸划分“各自的地盘”）。 */
    fun radius(k: FloatArray): Float = 1.5f * eyeDist(k)

    /** 返回有符号偏航比：鼻尖在已转正（眼线水平）坐标系下相对眼中点的横向偏移 / 眼距。 */
    fun yawSigned(k: FloatArray): Float {
        val ed = eyeDist(k)
        if (ed < 1e-3f) return 9f
        val ux = (k[2] - k[0]) / ed
        val uy = (k[3] - k[1]) / ed
        val mx = (k[0] + k[2]) / 2f
        val my = (k[1] + k[3]) / 2f
        val rx = k[4] - mx
        val ry = k[5] - my
        return (rx * ux + ry * uy) / ed
    }

    fun yawAbs(k: FloatArray): Float = abs(yawSigned(k))

    /** 有符号俯仰估计；正负号只用于参考照片分组，不作为质量门控。 */
    fun pitchSigned(k: FloatArray): Float {
        val ed = eyeDist(k)
        if (ed < 1e-3f) return 9f
        val ux = (k[2] - k[0]) / ed
        val uy = (k[3] - k[1]) / ed
        val vx = -uy
        val vy = ux
        val mx = (k[0] + k[2]) / 2f
        val my = (k[1] + k[3]) / 2f
        val nose = ((k[4] - mx) * vx + (k[5] - my) * vy) / ed
        val mouthX = (k[6] + k[8]) / 2f
        val mouthY = (k[7] + k[9]) / 2f
        val mouth = ((mouthX - mx) * vx + (mouthY - my) * vy) / ed
        if (mouth < 1e-3f) return 9f
        return nose / mouth - PITCH_NORMAL
    }

    /** 俯仰偏离正脸的程度（0 = 正脸）。 */
    fun pitchDeviation(k: FloatArray): Float = abs(pitchSigned(k))

    /** 够不够“正”，能拿来做身份比对（侧脸的特征向量不可靠）。 */
    fun frontal(k: FloatArray): Boolean = yawAbs(k) < 0.6f

    private fun ramp(v: Float, full: Float, zero: Float): Float {
        val t = ((v - full) / (zero - full)).coerceIn(0f, 1f)
        val s = t * t * (3f - 2f * t)
        return 1f - s
    }

    /** 0..1：朝向合适、检测可信就是 1；角度过大或置信度低就降到 0。 */
    fun quality(k: FloatArray, score: Float, strict: Boolean = false): Float {
        val yaw = if (strict) ramp(yawAbs(k), YAW_FULL, YAW_ZERO) else ramp(yawAbs(k), YAW_FULL_L, YAW_ZERO_L)
        val pitch = if (strict) ramp(pitchDeviation(k), PITCH_FULL, PITCH_ZERO)
        else ramp(pitchDeviation(k), PITCH_FULL_L, PITCH_ZERO_L)
        val sc = if (strict) ramp(-score, -SCORE_FULL, -SCORE_ZERO) else ramp(-score, -SCORE_FULL_L, -SCORE_ZERO_L)
        return minOf(yaw, pitch, sc)
    }
}
