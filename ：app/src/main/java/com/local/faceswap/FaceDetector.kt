package com.local.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import android.graphics.Bitmap
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** SCRFD（insightface det_10g）人脸检测，输出框和 5 点关键点。 */
class FaceDetector(private val env: OrtEnvironment, modelPath: String) {
    private val session = env.createSession(modelPath, Ort.options())
    private val inputName = session.inputNames.first()
    private val fullSize = 640
    private val roiSize = 320

    /** ROI 小尺寸检测是否可用（模型输入尺寸不固定才行）。出错一次后关闭，退回整帧检测。 */
    var roiOk = true
        private set

    fun detect(bmp: Bitmap, scoreThreshold: Float = 0.5f): List<DetectedFace> =
        detect(Frame.from(bmp), scoreThreshold)

    private fun bilerp(p00: Int, p10: Int, p01: Int, p11: Int, fx: Float, fy: Float, shift: Int): Float {
        val v00 = ((p00 shr shift) and 0xFF).toFloat()
        val v10 = ((p10 shr shift) and 0xFF).toFloat()
        val v01 = ((p01 shr shift) and 0xFF).toFloat()
        val v11 = ((p11 shr shift) and 0xFF).toFloat()
        val top = v00 + (v10 - v00) * fx
        val bot = v01 + (v11 - v01) * fx
        return top + (bot - top) * fy
    }

    fun detect(frame: Frame, scoreThreshold: Float = 0.5f): List<DetectedFace> =
        runDetect(frame, scoreThreshold, fullSize)

    /**
     * 只在上一帧人脸附近的一块区域里检测，输入缩到 320：比整帧 640 检测快得多。
     * 返回坐标已换算回整帧；不可用或出错返回 null（调用方退回整帧检测）。
     */
    fun detectRoi(frame: Frame, cx: Float, cy: Float, side: Float, scoreThreshold: Float = 0.5f): List<DetectedFace>? {
        if (!roiOk) return null
        val s = min(side.roundToInt(), min(frame.width, frame.height))
        if (s < 64) return null
        val rx = (cx - s / 2f).roundToInt().coerceIn(0, frame.width - s)
        val ry = (cy - s / 2f).roundToInt().coerceIn(0, frame.height - s)
        val sub = IntArray(s * s)
        for (y in 0 until s) System.arraycopy(frame.px, (ry + y) * frame.width + rx, sub, y * s, s)
        return try {
            runDetect(Frame(s, s, sub), scoreThreshold, roiSize).map { f ->
                DetectedFace(
                    f.x1 + rx, f.y1 + ry, f.x2 + rx, f.y2 + ry, f.score,
                    FloatArray(10) { i -> f.kps[i] + if (i % 2 == 0) rx else ry }
                )
            }
        } catch (e: Throwable) {
            roiOk = false
            null
        }
    }

    private fun runDetect(frame: Frame, scoreThreshold: Float, size: Int): List<DetectedFace> {
        val startNs = System.nanoTime()
        val w = frame.width
        val h = frame.height
        val src = frame.px
        val scale = min(size.toFloat() / w, size.toFloat() / h)
        val nw = max(1, (w * scale).roundToInt())
        val nh = max(1, (h * scale).roundToInt())

        // 缩放后的图贴在 640x640 左上角，其余补黑，和 insightface 的做法一致
        val plane = size * size
        val data = FloatArray(3 * plane)
        java.util.Arrays.fill(data, (0f - 127.5f) / 128f)
        for (y in 0 until nh) {
            val gy = ((y + 0.5f) / scale - 0.5f).coerceIn(0f, (h - 1).toFloat())
            val y0 = gy.toInt()
            val y1 = min(y0 + 1, h - 1)
            val fy = gy - y0
            for (x in 0 until nw) {
                val gx = ((x + 0.5f) / scale - 0.5f).coerceIn(0f, (w - 1).toFloat())
                val x0 = gx.toInt()
                val x1 = min(x0 + 1, w - 1)
                val fx = gx - x0
                val p00 = src[y0 * w + x0]
                val p10 = src[y0 * w + x1]
                val p01 = src[y1 * w + x0]
                val p11 = src[y1 * w + x1]
                val o = y * size + x
                data[o] = (bilerp(p00, p10, p01, p11, fx, fy, 16) - 127.5f) / 128f
                data[plane + o] = (bilerp(p00, p10, p01, p11, fx, fy, 8) - 127.5f) / 128f
                data[2 * plane + o] = (bilerp(p00, p10, p01, p11, fx, fy, 0) - 127.5f) / 128f
            }
        }

        val scores = HashMap<Int, FloatArray>()
        val boxes = HashMap<Int, FloatArray>()
        val kpss = HashMap<Int, FloatArray>()

        val input = OnnxTensor.createTensor(env, FloatBuffer.wrap(data), longArrayOf(1, 3, size.toLong(), size.toLong()))
        val result = session.run(mapOf(inputName to input))
        try {
            val count = session.outputNames.size
            for (i in 0 until count) {
                val t = result[i] as OnnxTensor
                val shape = t.info.shape
                val cols = shape[shape.size - 1].toInt()
                val fb = t.floatBuffer
                val arr = FloatArray(fb.remaining())
                fb.get(arr)
                val rows = arr.size / cols
                // 每个位置 2 个锚点：rows = (640/stride)^2 * 2
                val stride = (size / sqrt(rows / 2.0)).roundToInt()
                when (cols) {
                    1 -> scores[stride] = arr
                    4 -> boxes[stride] = arr
                    10 -> kpss[stride] = arr
                }
            }
        } finally {
            result.close()
            input.close()
        }

        val faces = ArrayList<DetectedFace>()
        for (stride in intArrayOf(8, 16, 32)) {
            val sc = scores[stride] ?: continue
            val bx = boxes[stride] ?: continue
            val kp = kpss[stride] ?: throw IllegalStateException("检测模型没有输出关键点")
            val fh = size / stride
            var idx = 0
            for (gy in 0 until fh) {
                for (gx in 0 until fh) {
                    for (a in 0 until 2) {
                        val s = sc[idx]
                        if (s >= scoreThreshold) {
                            val cx = (gx * stride).toFloat()
                            val cy = (gy * stride).toFloat()
                            val x1 = (cx - bx[idx * 4] * stride) / scale
                            val y1 = (cy - bx[idx * 4 + 1] * stride) / scale
                            val x2 = (cx + bx[idx * 4 + 2] * stride) / scale
                            val y2 = (cy + bx[idx * 4 + 3] * stride) / scale
                            val k = FloatArray(10)
                            for (j in 0 until 5) {
                                k[2 * j] = (cx + kp[idx * 10 + 2 * j] * stride) / scale
                                k[2 * j + 1] = (cy + kp[idx * 10 + 2 * j + 1] * stride) / scale
                            }
                            faces.add(DetectedFace(x1, y1, x2, y2, s, k))
                        }
                        idx++
                    }
                }
            }
        }
        val kept = nms(faces, 0.4f)
        detectNs += System.nanoTime() - startNs
        detectCalls++
        return kept
    }

    var detectNs = 0L
    var detectCalls = 0

    private fun nms(faces: MutableList<DetectedFace>, thr: Float): List<DetectedFace> {
        faces.sortByDescending { it.score }
        val keep = ArrayList<DetectedFace>()
        for (f in faces) {
            var ok = true
            for (k in keep) {
                if (iou(f, k) > thr) {
                    ok = false
                    break
                }
            }
            if (ok) keep.add(f)
        }
        return keep
    }

    private fun iou(a: DetectedFace, b: DetectedFace): Float {
        val ix1 = max(a.x1, b.x1)
        val iy1 = max(a.y1, b.y1)
        val ix2 = min(a.x2, b.x2)
        val iy2 = min(a.y2, b.y2)
        val iw = max(0f, ix2 - ix1)
        val ih = max(0f, iy2 - iy1)
        val inter = iw * ih
        val union = a.area + b.area - inter
        return if (union <= 0f) 0f else inter / union
    }

    fun close() {
        session.close()
    }
}
