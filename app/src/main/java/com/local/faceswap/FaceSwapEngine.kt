package com.local.faceswap

import ai.onnxruntime.OrtEnvironment
import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class SwapResult(val bitmap: Bitmap, val facesFound: Int, val facesSwapped: Int, val skippedByGate: Int)

class SourceIdentity(val embedding: FloatArray, val photosUsed: Int, val photosTotal: Int)

/** 视���里“要换的那个人”的跟踪状态。 */
class VideoTracker {
    var prevKps: FloatArray? = null
    var prevScore: Float = 1f
    var miss: Int = 0
    var gate: Float = 1f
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
    private val parser: FaceParser? = models.parser?.let { FaceParser(env, it.absolutePath) }
    private val swapKind: SwapKind = models.swap.kind
    private val converter: EmbeddingConverter? =
        if (models.swap.kind == SwapKind.SIMSWAP) models.converter?.let { EmbeddingConverter(env, it.absolutePath) } else null

    init {
        swapper.occluder = occluder
        swapper.regionParser = parser
        swapper.parallelOcc = true // 换脸推理很快，遮挡分割与它并行算
    }

    val hasOccluder: Boolean get() = occluder != null
    val hasLandmarker: Boolean get() = landmarker != null
    val hasParser: Boolean get() = parser != null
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
        val simswap = swapKind == SwapKind.SIMSWAP
        for (bmp in photos) {
            val faces = detector.detect(bmp)
            val best = faces.maxByOrNull { it.area } ?: continue
            // SimSwap 需要未归一化的原始向量，其他模型用归一化后的
            val emb = arcFace.embed(Frame.from(bmp), best, normalize = !simswap)
            for (i in sum.indices) sum[i] += emb[i]
            used++
        }
        if (used == 0) throw IllegalStateException("人脸照片里没有检测到人脸，请换一张正脸、清晰的照片")
        if (simswap) {
            val conv = converter ?: throw IllegalStateException("缺少 SimSwap 身份转换模型（arcface_converter_simswap.onnx）")
            for (i in sum.indices) sum[i] = sum[i] / used
            return SourceIdentity(conv.convert(sum), used, photos.size)
        }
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
            if (prev != null && tracker.miss < 10) {
                tracker.miss++
                // 检测短暂丢失（低头、抬头、头发挡住）时先原样保持，别一丢就淡出，淡出又淡入就是“闪”
                val g = tracker.gate * (if (tracker.miss <= 2) 0.97f else 0.85f)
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

        val pick = pickTarget(faces, tracker)
        val chosen = pick.first
        val matched = pick.second
        val refined = refineTracked(frame, chosen, tracker, matched)
        // 轻度平滑，只抑制检测噪声；当前帧占主导，避免表情/遮挡物动作滞后。
        val kps = if (matched && prev != null) {
            FloatArray(10) { i -> refined.kps[i] * 0.85f + prev[i] * 0.15f }
        } else {
            refined.kps
        }
        val tf = DetectedFace(chosen.x1, chosen.y1, chosen.x2, chosen.y2, chosen.score, kps)

        val continuous = matched && prev != null && tracker.miss == 0
        val usePrevCrop = temporalSmooth && continuous
        val raw = gateOf(tf)
        // 下降时每帧最多降 0.25（避免嘴角/检测瞬时抖动让脸一下子消失），上升时按一半的比例靠近
        // 上升时更快（0.7），下降时每帧最多降 0.2：慢降快升，避免来回忽明忽暗
        val g = if (raw < tracker.gate) max(raw, tracker.gate - 0.20f) else tracker.gate + (raw - tracker.gate) * 0.7f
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
                frame, out, tf, source.embedding, realOthers(faces, chosen), g,
                if (usePrevCrop) cached else null, 0.85f, reuse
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
        // 已经在跟踪这张脸时，检测门槛放低：侧脸、抬头、低头时检测分数会掉，门槛 0.5 会一下子丢脸
        val thr = if (pk != null && !allFaces) 0.3f else 0.5f
        if (!allFaces && pk != null && tr.miss == 0 && detector.roiOk && tr.sinceFull < fullDetectEvery - 1) {
            val c = FacePose.center(pk)
            val side = (7f * FacePose.eyeDist(pk)).coerceIn(128f, min(frame.width, frame.height).toFloat())
            val r = detector.detectRoi(frame, c[0], c[1], side, thr)
            if (r != null && r.isNotEmpty()) {
                tr.sinceFull++
                return r.sortedByDescending { it.area }
            }
        }
        tr.sinceFull = 0
        var found = detector.detect(frame, thr).sortedByDescending { it.area }
        // 还是没找到：再用更低的门槛试一次（分数太低的结果换脸力度会被自动压低，不会乱换）
        if (found.isEmpty() && pk != null && !allFaces) found = detector.detect(frame, 0.2f).sortedByDescending { it.area }
        return found
    }

    /** 参与“划分地盘”的其他人脸：只要可信的、而且不是压在本人脸上的假检测，否则会在换脸上挖出原脸的洞。 */
    private fun realOthers(faces: List<DetectedFace>, chosen: DetectedFace): List<DetectedFace> {
        val c = FacePose.center(chosen.kps)
        val r = max(FacePose.radius(chosen.kps), 1f)
        return faces.filter {
            it !== chosen && it.score >= 0.5f && dist(FacePose.center(it.kps), c) > 0.9f * r
        }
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

    /** 选离上一帧脸中心最近的脸（身份向量以前每帧都算，但从没参与选人，已删除）。 */
    private fun pickTarget(faces: List<DetectedFace>, tr: VideoTracker): Pair<DetectedFace, Boolean> {
        val prev = tr.prevKps ?: return Pair(faces[0], false)
        val pc = FacePose.center(prev)
        val pr = max(FacePose.radius(prev), 1f)
        // 门槛放低后会多出一些“假脸”（耳朵、嘴、半张脸）：优先在可信的脸里选，并排除大小差太多的
        val prevEye = FacePose.eyeDist(prev)
        val good = faces.filter { it.score >= 0.5f }
        val pool = if (good.isNotEmpty()) good else faces
        val sized = pool.filter {
            val e = FacePose.eyeDist(it.kps)
            e > prevEye * 0.4f && e < prevEye * 2.5f
        }.ifEmpty { pool }
        val chosen = sized.minByOrNull { face -> dist(FacePose.center(face.kps), pc) } ?: faces[0]
        val position = dist(FacePose.center(chosen.kps), pc) / pr
        return Pair(chosen, position < 2.5f)
    }

    private fun dist(a: FloatArray, b: FloatArray): Float {
        val dx = a[0] - b[0]
        val dy = a[1] - b[1]
        return sqrt(dx * dx + dy * dy)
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
        parser?.close()
        converter?.close()
        swapper.close()
    }
}
