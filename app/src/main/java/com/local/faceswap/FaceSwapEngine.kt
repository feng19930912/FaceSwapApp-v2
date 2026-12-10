package com.local.faceswap

import ai.onnxruntime.OrtEnvironment
import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class SwapResult(val bitmap: Bitmap, val facesFound: Int, val facesSwapped: Int, val skippedByGate: Int)

data class IdentityReference(val embedding: FloatArray, val yaw: Float, val pitch: Float, val quality: Float)

class SourceIdentity(
    val embedding: FloatArray,
    val photosUsed: Int,
    val photosTotal: Int,
    val references: List<IdentityReference> = emptyList(),
    private val normalizeFeatures: Boolean = true
) {
    private val hasPoseDiversity = references.size >= 3 &&
        ((references.maxOfOrNull { it.yaw } ?: 0f) - (references.minOfOrNull { it.yaw } ?: 0f) > 0.18f ||
         (references.maxOfOrNull { it.pitch } ?: 0f) - (references.minOfOrNull { it.pitch } ?: 0f) > 0.12f)
    private val poseEmbeddingCache = LinkedHashMap<Long, FloatArray>(32, 0.75f, true)

    /** 按目标帧姿态融合附近参考照；用全局向量作底，降低单张侧脸参考噪声带来的跳变。 */
    fun embeddingFor(targetKps: FloatArray): FloatArray {
        if (!hasPoseDiversity) return embedding
        val yaw = FacePose.yawSigned(targetKps)
        // 几何无效（例如嘴部关键点塌陷）时不要错误地跳到极侧脸身份向量。
        if (!yaw.isFinite() || kotlin.math.abs(yaw) >= 1.5f) return embedding
        val pitch = FacePose.pitchSigned(targetKps).takeIf { it.isFinite() && kotlin.math.abs(it) < 1.5f } ?: 0f
        val yawBin = (yaw * 12f).toInt().coerceIn(-24, 24)
        val pitchBin = (pitch * 12f).toInt().coerceIn(-18, 18)
        val key = ((yawBin + 32).toLong() shl 32) or (pitchBin + 32).toLong()
        synchronized(poseEmbeddingCache) { poseEmbeddingCache[key]?.let { return it } }
        val nearest = references.sortedBy {
            val dy = (it.yaw - yaw) / 0.42f
            val dp = (it.pitch - pitch) / 0.28f
            dy * dy + dp * dp + (1f - it.quality) * 0.25f
        }.take(3)
        if (nearest.isEmpty()) return embedding
        val sum = FloatArray(embedding.size)
        for (i in sum.indices) sum[i] = embedding[i] * 0.30f
        var total = 0.30f
        for (ref in nearest) {
            val dy = (ref.yaw - yaw) / 0.42f
            val dp = (ref.pitch - pitch) / 0.28f
            val distance = dy * dy + dp * dp
            val weight = (kotlin.math.exp((-0.5f * distance).toDouble()).toFloat() * ref.quality.coerceIn(0.35f, 1f)).coerceAtLeast(0.03f)
            for (i in sum.indices) sum[i] += ref.embedding[i] * weight
            total += weight
        }
        if (total <= 0f) return embedding
        for (i in sum.indices) sum[i] /= total
        if (normalizeFeatures) {
            var norm = 0f
            for (v in sum) norm += v * v
            norm = kotlin.math.sqrt(norm)
            if (norm > 1e-6f) for (i in sum.indices) sum[i] /= norm
        }
        synchronized(poseEmbeddingCache) {
            poseEmbeddingCache[key] = sum
            while (poseEmbeddingCache.size > 64) poseEmbeddingCache.remove(poseEmbeddingCache.entries.first().key)
        }
        return sum
    }
}

class VideoFrameSwapResult(val pixels: IntArray, val preparedFaces: List<PreparedFaceCache>)

/** 视频里“要换的那个人”的跟踪状态。 */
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
    val cacheSignature: String = listOfNotNull(
        models.swap.id,
        fingerprint(models.detector), fingerprint(models.swapper),
        fingerprint(models.landmarker), fingerprint(models.occluder), fingerprint(models.parser)
    ).joinToString("|")
    private val converter: EmbeddingConverter? =
        if (models.swap.kind == SwapKind.SIMSWAP) models.converter?.let { EmbeddingConverter(env, it.absolutePath) } else null

    private fun fingerprint(file: java.io.File?): String = if (file == null) "none" else
        "${file.name}:${file.length()}:${file.lastModified()}"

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
        val rawReferences = ArrayList<IdentityReference>()
        for (bmp in photos) {
            val frame = Frame.from(bmp)
            val faces = detector.detect(bmp)
            val best = faces.maxByOrNull { it.area } ?: continue
            val emb = arcFace.embed(frame, best, normalize = !simswap)
            for (i in sum.indices) sum[i] += emb[i]
            val poseKps = refine(frame, best).kps
            val yaw = FacePose.yawSigned(poseKps)
            val pitch = FacePose.pitchSigned(poseKps).takeIf { it.isFinite() && kotlin.math.abs(it) < 1.5f } ?: 0f
            if (yaw.isFinite() && kotlin.math.abs(yaw) < 1.5f) {
                rawReferences.add(IdentityReference(emb.copyOf(), yaw, pitch, best.score.coerceIn(0f, 1f)))
            }
            used++
        }
        if (used == 0) throw IllegalStateException("人脸照片里没有检测到人脸，请换一张清晰、面部无遮挡的照片")
        if (simswap) {
            val conv = converter ?: throw IllegalStateException("缺少 SimSwap 身份转换模型（arcface_converter_simswap.onnx）")
            for (i in sum.indices) sum[i] = sum[i] / used
            val convertedRefs = rawReferences.map { ref ->
                IdentityReference(conv.convert(ref.embedding), ref.yaw, ref.pitch, ref.quality)
            }
            return SourceIdentity(conv.convert(sum), used, photos.size, convertedRefs, normalizeFeatures = false)
        }
        normalize(sum)
        return SourceIdentity(sum, used, photos.size, rawReferences, normalizeFeatures = true)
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
            swapper.swapFace(frame, out, tf, source.embeddingFor(tf.kps), faces.filter { it !== f }, gate)
            swapped++
        }
        val bmp = Bitmap.createBitmap(out, frame.width, frame.height, Bitmap.Config.ARGB_8888)
        return SwapResult(bmp, faces.size, swapped, skipped)
    }

    fun swapVideoFrame(frame: Frame, source: SourceIdentity, allFaces: Boolean, tracker: VideoTracker): IntArray =
        swapVideoFrameWithCache(frame, source, allFaces, tracker).pixels

    /** 首次视频处理：逐帧换脸，并把身份无关的目标输入/变换/遮挡信息交给缓存层。 */
    fun swapVideoFrameWithCache(
        frame: Frame,
        source: SourceIdentity,
        allFaces: Boolean,
        tracker: VideoTracker
    ): VideoFrameSwapResult {
        val faces = detectForVideo(frame, tracker, allFaces)
        val out = frame.px.copyOf()
        val prepared = ArrayList<PreparedFaceCache>()

        if (allFaces) {
            for (f in faces) {
                val tf = refine(frame, f)
                val g = videoGateOf(tf)
                if (g > 0.02f) {
                    val result = swapper.swapFaceWithCache(
                        frame, out, tf, source.embeddingFor(tf.kps), faces.filter { it !== f }, g
                    )
                    prepared.add(result.cache)
                }
            }
            return VideoFrameSwapResult(out, prepared)
        }

        val prev = tracker.prevKps
        if (faces.isEmpty()) {
            val previousHardPose = prev != null &&
                (FacePose.yawAbs(prev) > 0.24f || FacePose.pitchDeviation(prev) > 0.16f)
            val maxMissFrames = if (previousHardPose) 1 else 2
            if (prev != null && tracker.miss < maxMissFrames) {
                tracker.miss++
                // 只允许极短的检测空窗；侧脸/低头最多沿用一帧旧几何，避免长时间把旧姿态贴到新画面。
                val g = tracker.gate * 0.98f
                tracker.gate = g
                if (g > 0.02f) {
                    val held = DetectedFace(0f, 0f, 0f, 0f, tracker.prevScore, prev)
                    val result = swapper.swapFaceWithCache(frame, out, held, source.embeddingFor(prev), emptyList(), g)
                    prepared.add(result.cache)
                }
                tracker.prevCrop = null
            } else {
                tracker.prevKps = null
                tracker.refOffset = null
                tracker.prevCrop = null
            }
            return VideoFrameSwapResult(out, prepared)
        }

        val pick = pickTarget(faces, tracker)
        val chosen = pick.first
        val matched = pick.second
        val refined = refineTracked(frame, chosen, tracker, matched)
        val motion = if (matched && prev != null) {
            var delta = 0f
            for (i in 0 until 10) delta = max(delta, abs(refined.kps[i] - prev[i]))
            delta / max(FacePose.eyeDist(prev), 1f)
        } else 1f
        // 大幅转头/低头时让当前帧占绝对主导，避免旧关键点把脸贴偏。
        val previousWeight = if (motion > 0.07f) 0.03f else 0.10f
        val kps = if (matched && prev != null) {
            FloatArray(10) { i -> refined.kps[i] * (1f - previousWeight) + prev[i] * previousWeight }
        } else refined.kps
        val tf = DetectedFace(chosen.x1, chosen.y1, chosen.x2, chosen.y2, chosen.score, kps)

        val continuous = matched && prev != null && tracker.miss == 0
        val challengingPose = FacePose.yawAbs(kps) > 0.24f || FacePose.pitchDeviation(kps) > 0.16f || motion > 0.07f
        val raw = videoGateOf(tf)
        // 视频门控不再把单次异常的俯仰几何值直接降到 0，避免一帧检测抖动造成整脸闪回。
        val g = if (raw < tracker.gate) max(raw, tracker.gate - 0.12f) else tracker.gate + (raw - tracker.gate) * 0.8f
        tracker.gate = g
        tracker.prevKps = kps
        tracker.prevScore = chosen.score
        tracker.miss = 0

        if (g > 0.02f) {
            val yaw = FacePose.yawAbs(kps)
            val pitch = FacePose.pitchDeviation(kps)
            val cached = tracker.prevCrop
            // 稳定正脸可隔帧推理；侧脸、低头、转头及表情变化时必须逐帧推理。
            val allowReuse = !challengingPose && swapEvery > 1 && continuous && cached != null &&
                tracker.sinceSwap < swapEvery - 1 &&
                abs(yaw - tracker.cropYaw) < 0.08f && abs(pitch - tracker.cropPitch) < 0.05f
            val reuse = if (allowReuse) cached else null
            val smoothWeight = if (challengingPose) 0.96f else 0.90f
            val result = swapper.swapFaceWithCache(
                frame, out, tf, source.embeddingFor(kps), realOthers(faces, chosen), g,
                if (temporalSmooth && continuous) cached else null,
                smoothWeight, reuse
            )
            prepared.add(result.cache)
            if (reuse != null) {
                tracker.sinceSwap++
            } else {
                tracker.prevCrop = result.swapped
                tracker.sinceSwap = 0
                tracker.cropYaw = yaw
                tracker.cropPitch = pitch
            }
        } else {
            tracker.prevCrop = null
        }
        return VideoFrameSwapResult(out, prepared)
    }

    /** 缓存回放：不再检测、不再跑关键点、不再运行 XSeg/BiSeNet，只做新身份推理和贴回。 */
    fun swapPreparedVideoFrame(
        frame: Frame,
        source: SourceIdentity,
        preparedFaces: List<PreparedFaceCache>,
        state: PreparedSwapTrackState
    ): IntArray {
        val out = frame.px.copyOf()
        for (i in preparedFaces.indices) {
            val data = preparedFaces[i]
            while (state.previousCrops.size <= i) state.previousCrops.add(null)
            while (state.previousKps.size <= i) state.previousKps.add(null)
            while (state.framesSinceSwap.size <= i) state.framesSinceSwap.add(0)

            val previousCrop = state.previousCrops[i]
            val previousKps = state.previousKps[i]
            val motion = if (previousKps != null) {
                var delta = 0f
                for (k in 0 until 10) delta = max(delta, abs(data.selfKps[k] - previousKps[k]))
                delta / max(FacePose.eyeDist(previousKps), 1f)
            } else 1f
            val yaw = FacePose.yawAbs(data.selfKps)
            val pitch = FacePose.pitchDeviation(data.selfKps)
            val challengingPose = yaw > 0.24f || pitch > 0.16f || motion > 0.07f
            val canReuse = !challengingPose && previousCrop != null &&
                state.framesSinceSwap[i] < 1 && previousKps != null &&
                abs(yaw - FacePose.yawAbs(previousKps)) < 0.08f &&
                abs(pitch - FacePose.pitchDeviation(previousKps)) < 0.05f
            val reuse = if (canReuse) previousCrop else null
            val smoothPrevious = if (!canReuse) previousCrop else null
            val identity = if (canReuse) source.embedding else source.embeddingFor(data.selfKps)
            val swapped = swapper.swapPreparedFace(
                frame, out, data, identity,
                prevCrop = smoothPrevious,
                blend = if (challengingPose) 0.96f else 0.90f,
                reuse = reuse
            )
            if (canReuse) {
                state.framesSinceSwap[i] = state.framesSinceSwap[i] + 1
            } else {
                state.previousCrops[i] = swapped
                state.framesSinceSwap[i] = 0
            }
            state.previousKps[i] = data.selfKps.copyOf()
        }
        while (state.previousCrops.size > preparedFaces.size) state.previousCrops.removeAt(state.previousCrops.lastIndex)
        while (state.previousKps.size > preparedFaces.size) state.previousKps.removeAt(state.previousKps.lastIndex)
        while (state.framesSinceSwap.size > preparedFaces.size) state.framesSinceSwap.removeAt(state.framesSinceSwap.lastIndex)
        return out
    }

    private fun videoGateOf(f: DetectedFace): Float {
        val score = ((f.score - 0.12f) / 0.50f).coerceIn(0.68f, 1f)
        val yaw = FacePose.yawAbs(f.kps)
        val yawFactor = when {
            !yaw.isFinite() -> 0.72f
            yaw <= 0.70f -> 1f
            yaw >= 1.45f -> 0.76f
            else -> 1f - (yaw - 0.70f) / 0.75f * 0.24f
        }
        val pitch = FacePose.pitchDeviation(f.kps)
        // 俯仰估计在嘴部被遮挡/闭合时可能失真；失真值不参与硬门控。
        val pitchFactor = if (!pitch.isFinite() || pitch > 1.4f) 0.96f else
            (1f - max(0f, pitch - 0.45f) * 0.12f).coerceIn(0.86f, 1f)
        return (score * yawFactor * pitchFactor).coerceIn(0.62f, 1f)
    }

    private fun detectForVideo(frame: Frame, tr: VideoTracker, allFaces: Boolean): List<DetectedFace> {
        val pk = tr.prevKps
        val hardPose = pk != null && (FacePose.yawAbs(pk) > 0.24f || FacePose.pitchDeviation(pk) > 0.16f)
        val threshold = when {
            allFaces -> 0.5f
            hardPose -> 0.18f
            pk != null -> 0.28f
            else -> 0.5f
        }
        // 正脸保持 ROI 快速路径；侧脸/低头禁用旧 ROI，直接整帧重新检测，避免脸转出 ROI 后丢失。
        if (!allFaces && !hardPose && pk != null && tr.miss == 0 && detector.roiOk && tr.sinceFull < fullDetectEvery - 1) {
            val c = FacePose.center(pk)
            val side = (7f * FacePose.eyeDist(pk)).coerceIn(160f, min(frame.width, frame.height).toFloat())
            val r = detector.detectRoi(frame, c[0], c[1], side, threshold)
            if (r != null && r.isNotEmpty()) {
                tr.sinceFull++
                return r.sortedByDescending { it.area }
            }
        }
        tr.sinceFull = 0
        var found = detector.detect(frame, threshold).sortedByDescending { it.area }
        if (found.isEmpty() && pk != null && !allFaces) {
            found = detector.detect(frame, if (hardPose) 0.12f else 0.20f).sortedByDescending { it.area }
        }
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
        val yaw = FacePose.yawAbs(f.kps)
        val pitch = FacePose.pitchDeviation(f.kps)
        val hardPose = yaw > 0.22f || pitch > 0.14f
        if (hardPose) {
            // 侧脸/低头不能复用上一帧的关键点偏移；每帧重新精修，失败则回退到当前检测器结果。
            tr.refOffset = null
            tr.sinceRefine = 0
            return refine(frame, f)
        }
        if (adaptiveRefine && matched && f.score > 0.82f) {
            tr.refOffset = null
            return f
        }
        val off = tr.refOffset
        val interval = refineEvery.coerceIn(1, 8)
        if (interval > 1 && matched && off != null && tr.sinceRefine < interval - 1) {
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
