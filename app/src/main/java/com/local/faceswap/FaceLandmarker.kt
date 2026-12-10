package com.local.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.FloatBuffer
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * 2DFAN4 人脸 68 点关键点：比检测模型自带的 5 点在侧脸、歪头、部分遮挡时准得多。
 * 做法与 FaceFusion 一致：按检测框把脸缩放到最长边 195px、居中放进 256x256（先按双眼连线转正），
 * 输入 CHW、/255；输出 68 点（64x64 热图坐标）和热图。再取两眼中心、鼻尖、两嘴角还原成 5 点。
 */
class FaceLandmarker(private val env: OrtEnvironment, modelPath: String) {
    private val session = Ort.session(env, modelPath)
    private val inputName = session.inputNames.first()
    private val size = 256

    var ns = 0L
    var calls = 0

    /** 返回精修后的 5 点（原图坐标）；分数太低或结果离谱就返回 null，调用方继续用检测模型的 5 点。 */
    fun refine(frame: Frame, face: DetectedFace): FloatArray? {
        val t0 = System.nanoTime()
        try {
            val k = face.kps
            val theta = atan2(k[3] - k[1], k[2] - k[0])
            val m = max(max(face.x2 - face.x1, face.y2 - face.y1), 1f)
            val s = 195f / m
            val cx = (face.x1 + face.x2) / 2f
            val cy = (face.y1 + face.y2) / 2f
            // 旋转 -theta（让双眼连线水平）+ 缩放 + 把框中心放到裁剪图中心
            val a = s * cos(theta)
            val b = -s * sin(theta)
            val tx = size / 2f - (a * cx - b * cy)
            val ty = size / 2f - (b * cx + a * cy)
            val aff = Affine(a, b, tx, ty)
            val inv = aff.inverse()

            val crop = Align.warp(frame, inv, size)
            val plane = size * size
            val chw = FloatArray(3 * plane)
            for (i in 0 until plane) {
                for (c in 0..2) chw[c * plane + i] = crop[i * 3 + c] / 255f
            }

            val input = OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), longArrayOf(1, 3, size.toLong(), size.toLong()))
            val result = session.run(mapOf(inputName to input))
            var landmarks: FloatArray? = null
            var heat: FloatArray? = null
            try {
                for (i in 0 until session.outputNames.size) {
                    val t = result[i] as OnnxTensor
                    val fb = t.floatBuffer
                    val arr = FloatArray(fb.remaining())
                    fb.get(arr)
                    // 68 点（68*2 或 68*3 个数）比热图（68*64*64）小得多，按数量区分
                    if (arr.size <= 68 * 4) landmarks = arr else heat = arr
                }
            } finally {
                result.close()
                input.close()
            }
            val lm = landmarks ?: return null
            val hm = heat ?: return null

            // 逐点提取热图置信度。侧脸时远侧眼睛/轮廓点可能不可见，不能让少数低置信点拖垮整张脸。
            val per = hm.size / 68
            val pointConfidence = FloatArray(68)
            for (p in 0 until 68) {
                var mx = 0f
                for (j in 0 until per) {
                    val v = hm[p * per + j]
                    if (v > mx) mx = v
                }
                pointConfidence[p] = (mx / 0.9f).coerceIn(0f, 1f)
            }
            val sortedConfidence = pointConfidence.sortedDescending()
            val visibleCount = if (FacePose.yawAbs(k) > 0.25f) 48 else 56
            val score = sortedConfidence.take(visibleCount).average().toFloat()
            val hardPose = FacePose.yawAbs(k) > 0.22f || FacePose.pitchDeviation(k) > 0.14f
            if (score < (if (hardPose) 0.30f else 0.43f)) return null

            val cols = lm.size / 68
            val px = FloatArray(68)
            val py = FloatArray(68)
            for (p in 0 until 68) {
                val u = lm[p * cols] / 64f * size
                val v = lm[p * cols + 1] / 64f * size
                px[p] = inv.x(u, v)
                py[p] = inv.y(u, v)
            }
            val out = FloatArray(10)
            fun weightedMean(from: Int, to: Int, xs: FloatArray, fallback: Float): Float {
                var acc = 0f
                var weight = 0f
                for (i in from until to) {
                    val w = pointConfidence[i].coerceAtLeast(0.02f)
                    acc += xs[i] * w
                    weight += w
                }
                return if (weight < 0.20f) fallback else acc / weight
            }
            // 被遮挡的远侧眼睛降低可信度，必要时退回 SCRFD 当前帧关键点，不沿用上一帧的偏移。
            out[0] = weightedMean(36, 42, px, k[0]); out[1] = weightedMean(36, 42, py, k[1])
            out[2] = weightedMean(42, 48, px, k[2]); out[3] = weightedMean(42, 48, py, k[3])
            out[4] = if (pointConfidence[30] > 0.12f) px[30] else k[4]
            out[5] = if (pointConfidence[30] > 0.12f) py[30] else k[5]
            out[6] = if (pointConfidence[48] > 0.10f) px[48] else k[6]
            out[7] = if (pointConfidence[48] > 0.10f) py[48] else k[7]
            out[8] = if (pointConfidence[54] > 0.10f) px[54] else k[8]
            out[9] = if (pointConfidence[54] > 0.10f) py[54] else k[9]

            // 防呆：精修结果和检测点的整体位置差得太远，说明这次输出不可信
            var dx = 0f
            var dy = 0f
            for (i in 0 until 5) {
                dx += out[2 * i] - k[2 * i]
                dy += out[2 * i + 1] - k[2 * i + 1]
            }
            dx /= 5f
            dy /= 5f
            if (sqrt(dx * dx + dy * dy) > (if (hardPose) 0.48f else 0.35f) * m) return null
            for (v in out) if (v.isNaN()) return null
            return out
        } finally {
            ns += System.nanoTime() - t0
            calls++
        }
    }

    fun close() {
        session.close()
    }
}
