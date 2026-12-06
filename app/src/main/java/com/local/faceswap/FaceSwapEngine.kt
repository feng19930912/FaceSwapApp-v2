package com.local.faceswap

import ai.onnxruntime.OrtEnvironment
import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class SwapResult(val bitmap: Bitmap, val facesFound: Int, val facesSwapped: Int, val skippedByGate: Int)

class SourceIdentity(val embedding: FloatArray, val photosUsed: Int, val photosTotal: Int)

/** 视频里“要换的那个人”的跟踪状态。 */
class VideoTracker {
    var prevKps: FloatArray? = null
    var prevScore: Float = 1f
    var miss: Int = 0
    var gate: Float = 1f
    var lockEmb: FloatArray? = null
    var refOffset: FloatArray? = null
    var sinceRefine: Int = 0
    var prevCrop: FloatArray? = null
    var sinceFull: Int = 0
    var sinceSwap: Int = 0
    var cropYaw: Float = 0f
    var cropPitch: Float = 0f
}

class FaceSwapEngine(models: ModelStore.Models, useNnapi: Boolean = false) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val detector = FaceDetector(env, models.detector.absolutePath)
    private val arcFace = ArcFace(env, models.arcface.absolutePath)
    private val swapper = FaceSwapper(env, models.swapper.absolutePath, useNnapi, models.swap)
    private val occluder: FaceOccluder? = models.occluder?.let { FaceOccluder(env, it.absolutePath) }
    private val landmarker: FaceLandmarker? = models.landmarker?.let { FaceLandmarker(env, it.absolutePath) }

    init {
        swapper.occluder = occluder
        swapper.parallelOcc = useNnapi
    }

    val hasOccluder: Boolean get() = occluder != null
    val hasLandmarker: Boolean get() = landmarker != null
    var strictMode: Boolean = false
    var preciseLandmarks: Boolean = true
    var refineEvery: Int = 1
    var adaptiveRefine: Boolean = false
    var fullDetectEvery: Int = 6
    var temporalSmooth: Boolean = true
    var swapEvery: Int = 1

    fun setOcclusion(enabled: Boolean) {
        swapper.occlusionEnabled = enabled
    }

    fun resetTiming() {
        swapper.occNs = 0L
        detector.detectNs = 0L
        detector.detectCalls = 0
        swapper.warpNs = 0L
        swapper.inferNs = 0L
        swapper.pasteNs = 0L
        swapper.calls = 0
        landmarker?.ns = 0L
        landmarker?.calls = 0
    }

    fun timingSummary(): String {
        val d = if (detector.detectCalls > 0) detector.detectNs / 1e6 / detector.detectCalls else 0.0
        val n = max(1, swapper.calls)
        val w = swapper.warpNs / 1e6 / n
        val i = swapper.inferNs / 1e6 / n
        val p = swapper.pasteNs / 1e6 / n
        val o = swapper.occNs / 1e6 / n
        val lm = landmarker
        val l = if (lm != null && lm.calls > 0) lm.ns / 1e6 / lm.calls else 0.0
        return "平均每次：检测 ${d.toInt()}ms，关键点 ${l.toInt()}ms，裁剪 ${w.toInt()}ms，遮挡 ${o.toInt()}ms${if (swapper.parallelOcc) "（与换脸并行）" else ""}，" +
            "换脸推理 ${i.toInt()}ms，贴回 ${p.toInt()}ms"
    }

    fun buildSource(photos: List<Bitmap>): SourceIdentity {
        val sum = FloatArray(512)
        var used = 0
        for (bmp in photos) {
            val faces = detector.detect(bmp)
            val best = faces.maxByOrNull { it.area } ?: continue
            val emb = arcFace.embed(Frame.from(bmp), best)
            for (i in sum.indices) sum[i] += emb[i]
            used++
        }
        if (used == 0) throw IllegalStateException("人脸照片里没有检测到人脸，请换一张正脸、清晰的照片")
        normalize(sum)
        return SourceIdentity(sum, used, photos.size)
    }

    fun swap(target: Bitmap, source: SourceIdentity, allFaces: Boolean): SwapResult {
        val faces = detector.detect(target).sortedByDescending { it.area }
        if (faces.isEmpty()) throw IllegalStateException("目标图片里没有检测到人脸")
        val frame = Frame.from(target)
        val out = frame.px.copyOf()
        val chosen = if (allFaces) faces else listOf(faces[0])
        var swapped = 0
        var skipped = 0
        for (f in chosen) {
            val tf = refine(frame, f)
            val gate = gateOf(tf)
            if (gate <= 0.02f) {
                skipped++
                continue
            }
            swapper.swapFace(frame, out, tf, source.embedding, faces.filter { it !== f }, gate)
            swapped++
        }
        val bmp = Bitmap.createBitmap(out, frame.width, frame.height, Bitmap.Config.ARGB_8888)
        return SwapResult(bmp, faces.size, swapped, skipped)
    }

    fun swapVideoFrame(frame: Frame, source: SourceIdentity, allFaces: Boolean, tracker: VideoTracker): IntArray {
        val faces = detectForVideo(frame, tracker, allFaces)
        val out = frame.px.copyOf()

        if (allFaces) {
            for (f in faces) {
                val tf = refine(frame, f)
                val g = gateOf(tf)
                if (g > 0.02f) swapper.swapFace(frame, out, tf, source.embedding, faces.filter { it !== f }, g)
            }
            return out
        }

        val prev = tracker.prevKps
        if (faces.isEmpty()) {
            if (prev != null && tracker.miss < 6) {
                tracker.miss++
                val g = tracker.gate * 0.75f
                tracker.gate = g
                if (g > 0.02f) {
                    val held = DetectedFace(0f, 0f, 0f, 0f, tracker.prevScore, prev)
                    swapper.swapFace(frame, out, held, source.embedding, emptyList(), g)
                }
                tracker.prevCrop = null
            } else {
                tracker.prevKps = null
            }
            return out
        }

        val pick = pickTarget(frame, faces, tracker)
        val chosen = pick.first
        val matched = pick.second
        val refined = refineTracked(frame, chosen, tracker, matched)
        val kps = if (matched && prev != null) {
            val currentCenter = FacePose.center(refined.kps)
            val previousCenter = FacePose.center(prev)
            if (dist(currentCenter, previousCenter) < 2f) {
                prev.copyOf()
            } else {
                FloatArray(10) { i -> refined.kps[i] * 0.4f + prev[i] * 0.6f }
            }
        } else {
            refined.kps
        }
        val tf = DetectedFace(chosen.x1, chosen.y1, chosen.x2, chosen.y2, chosen.score, kps)

        val continuous = matched && prev != null && tracker.miss == 0
        val usePrevCrop = temporalSmooth && continuous
        val raw = gateOf(tf)
        val g = if (raw < tracker.gate) raw else 0.5f * raw + 0.5f * tracker.gate
        tracker.gate = g
        tracker.prevKps = kps
        tracker.prevScore = chosen.score
        tracker.miss = 0

        if (g > 0.02f) {
            val yaw = FacePose.yawAbs(kps)
            val pitch = FacePose.pitchDeviation(kps)
            val cached = tracker.prevCrop
            val reuse = if (swapEvery > 1 && continuous && cached != null &&
                tracker.sinceSwap < swapEvery - 1 &&
                abs(yaw - tracker.cropYaw) < 0.15f && abs(pitch - tracker.cropPitch) < 0.10f
            ) cached else null
            val result = swapper.swapFace(
                frame, out, tf, source.embedding, faces.filter { it !== chosen }, g,
                if (usePrevCrop) cached else null, 0.7f, reuse
            )
            if (reuse != null) {
                tracker.sinceSwap++
            } else {
                tracker.prevCrop = result
                tracker.sinceSwap = 0
                tracker.cropYaw = yaw
                tracker.cropPitch = pitch
            }
        } else {
            tracker.prevCrop = null
        }
        return out
    }

    private fun detectForVideo(frame: Frame, tr: VideoTracker, allFaces: Boolean): List<DetectedFace> {
        val pk = tr.prevKps
        if (!allFaces && pk != null && tr.miss == 0 && detector.roiOk && tr.sinceFull < fullDetectEvery - 1) {
            val c = FacePose.center(pk)
            val side = (7f * FacePose.eyeDist(pk)).coerceIn(128f, min(frame.width, frame.height).toFloat())
            val r = detector.detectRoi(frame, c[0], c[1], side)
            if (r != null && r.isNotEmpty()) {
                tr.sinceFull++
                return r.sortedByDescending { it.area }
            }
        }
        tr.sinceFull = 0
        return detector.detect(frame).sortedByDescending { it.area }
    }

    private fun gateOf(f: DetectedFace): Float = FacePose.quality(f.kps, f.score, strictMode)

    private fun refine(frame: Frame, f: DetectedFace): DetectedFace {
        if (!preciseLandmarks) return f
        val lm = landmarker ?: return f
        val k = lm.refine(frame, f) ?: return f
        return DetectedFace(f.x1, f.y1, f.x2, f.y2, f.score, k)
    }

    private fun refineTracked(frame: Frame, f: DetectedFace, tr: VideoTracker, matched: Boolean): DetectedFace {
        if (!preciseLandmarks || landmarker == null) return f
        if (adaptiveRefine && matched && f.score > 0.75f &&
            FacePose.yawAbs(f.kps) < 0.30f && FacePose.pitchDeviation(f.kps) < 0.12f
        ) {
            tr.refOffset = null
            return f
        }
        val off = tr.refOffset
        if (refineEvery > 1 && matched && off != null && tr.sinceRefine < refineEvery - 1) {
            tr.sinceRefine++
            return DetectedFace(f.x1, f.y1, f.x2, f.y2, f.score, FloatArray(10) { i -> f.kps[i] + off[i] })
        }
        val r = refine(frame, f)
        tr.refOffset = if (r.kps !== f.kps) FloatArray(10) { i -> r.kps[i] - f.kps[i] } else null
        tr.sinceRefine = 0
        return r
    }

    private fun pickTarget(frame: Frame, faces: List<DetectedFace>, tr: VideoTracker): Pair<DetectedFace, Boolean> {
        val prev = tr.prevKps
        if (prev == null) {
            val first = faces[0]
            if (tr.lockEmb == null && FacePose.frontal(first.kps)) tr.lockEmb = arcFace.embed(frame, first)
            return Pair(first, false)
        }
        val pc = FacePose.center(prev)
        val pr = max(FacePose.radius(prev), 1f)
        val chosen = faces.minByOrNull { face -> dist(FacePose.center(face.kps), pc) } ?: faces[0]
        val position = dist(FacePose.center(chosen.kps), pc) / pr

        val lock = tr.lockEmb
        if (lock != null && FacePose.frontal(chosen.kps)) {
            val embedding = arcFace.embed(frame, chosen)
            val similarity = dot(lock, embedding)
            if (similarity > 0.5f) {
                val mixed = FloatArray(512) { i -> 0.92f * lock[i] + 0.08f * embedding[i] }
                normalize(mixed)
                tr.lockEmb = mixed
            }
        } else if (lock == null && FacePose.frontal(chosen.kps)) {
            tr.lockEmb = arcFace.embed(frame, chosen)
        }
        return Pair(chosen, position < 2.5f)
    }

    private fun dist(a: FloatArray, b: FloatArray): Float {
        val dx = a[0] - b[0]
        val dy = a[1] - b[1]
        return sqrt(dx * dx + dy * dy)
    }

    private fun dot(a: FloatArray, b: FloatArray): Float {
        var s = 0f
        for (i in a.indices) s += a[i] * b[i]
        return s
    }

    private fun normalize(v: FloatArray) {
        var norm = 0f
        for (x in v) norm += x * x
        norm = sqrt(norm)
        if (norm > 0f) for (i in v.indices) v[i] = v[i] / norm
    }

    fun close() {
        detector.close()
        arcFace.close()
        occluder?.close()
        landmarker?.close()
        swapper.close()
    }
}
