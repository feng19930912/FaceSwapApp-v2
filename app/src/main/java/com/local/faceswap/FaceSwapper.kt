package com.local.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

class FaceSwapper(
    private val env: OrtEnvironment,
    modelPath: String,
    useNnapi: Boolean = false,
    private val spec: SwapModelSpec = SwapModels.DEFAULT
) {
    private val session = Ort.session(env, modelPath)

    // 对齐时各关键点的权重：左眼、右眼、鼻尖、左嘴角、右嘴角。
    // 嘴角会随表情、说话、嘴里有东西而移动，权重调低，裁剪就不会跟着嘴角晃。
    private val ALIGN_WEIGHTS = floatArrayOf(1f, 1f, 1f, 0.4f, 0.4f)

    var warpNs = 0L
    var inferNs = 0L
    var pasteNs = 0L
    var occNs = 0L
    var calls = 0
    var occluder: FaceOccluder? = null
    var regionParser: FaceParser? = null
    var occlusionEnabled = true
    var parallelOcc = false
    private val occPool = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
        Thread(r, "occ-seg").apply { isDaemon = true }
    }
    // 脸部区域分割（BiSeNet）单独一个线程，和 XSeg 同时算
    private val parserPool = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
        Thread(r, "region-parser").apply { isDaemon = true }
    }

    private val sourceName: String
    private val targetName: String
    private val size = spec.size
    private val emap: FloatArray? = if (spec.kind == SwapKind.INSWAPPER) loadEmap(modelPath) else null
    private var lastSrcIn: FloatArray? = null
    private var lastSrcOut: FloatArray? = null
    private var lastSourceVector: FloatArray? = null
    private var cachedSourceTensor: OnnxTensor? = null

    init {
        val names = session.inputNames.toList()
        sourceName = names.firstOrNull { it.contains("source", ignoreCase = true) } ?: names[0]
        targetName = names.firstOrNull { it.contains("target", ignoreCase = true) } ?: names[1]
    }

    private fun loadEmap(path: String): FloatArray {
        val file = java.io.File(path)
        // 先按形状 512x512 找 emap；找不到再退回“最后一个 initializer”的老办法
        val tensor = OnnxInitializer.findMatrix(file, 512L, 512L) ?: OnnxInitializer.readLast(file)
        if (tensor.data.size != 512 * 512) {
            throw IllegalStateException("InSwapper 的身份转换矩阵大小不对（${tensor.data.size}），这个模型文件可能不是 inswapper_128")
        }
        return tensor.data
    }

    private fun sourceVector(embedding: FloatArray): FloatArray {
        val matrix = emap ?: return embedding
        if (lastSrcIn === embedding) return lastSrcOut!!
        val output = FloatArray(512)
        for (i in 0 until 512) {
            val value = embedding[i]
            val row = i * 512
            for (j in 0 until 512) output[j] += value * matrix[row + j]
        }
        lastSrcIn = embedding
        lastSrcOut = output
        return output
    }

    fun swapFace(
        frame: Frame,
        out: IntArray,
        face: DetectedFace,
        sourceEmbedding: FloatArray,
        others: List<DetectedFace> = emptyList(),
        gate: Float = 1f,
        prevCrop: FloatArray? = null,
        blend: Float = 0.7f,
        reuse: FloatArray? = null
    ): FloatArray = swapFaceWithCache(
        frame, out, face, sourceEmbedding, others, gate, prevCrop, blend, reuse
    ).swapped

    /** 首次处理：完成推理的同时导出可持久化的“身份无关”数据，供二次换脸复用。 */
    fun swapFaceWithCache(
        frame: Frame,
        out: IntArray,
        face: DetectedFace,
        sourceEmbedding: FloatArray,
        others: List<DetectedFace> = emptyList(),
        gate: Float = 1f,
        prevCrop: FloatArray? = null,
        blend: Float = 0.7f,
        reuse: FloatArray? = null
    ): SwapFaceOutput {
        val t0 = System.nanoTime()
        val aff = Align.estimate(face.kps, spec.template, size, alignmentWeights(face.kps))
        val inv = aff.inverse()
        val crop = Align.warp(frame, inv, size)
        val targetHwc = ByteArray(crop.size) { i -> crop[i].roundToInt().coerceIn(0, 255).toByte() }
        val chw = preprocess(targetHwc)

        val oc = occluder
        val occCrop: FloatArray = if (occlusionEnabled && oc != null && size != 256) {
            Align.warp(frame, Align.estimate(face.kps, spec.template, 256, alignmentWeights(face.kps)).inverse(), 256)
        } else crop
        val occTask = java.util.concurrent.Callable<Pair<FloatArray, Long>> {
            val start = System.nanoTime()
            val rp = regionParser
            val regionFuture = if (rp != null) parserPool.submit(java.util.concurrent.Callable { rp.mask(occCrop) }) else null
            val mask = oc!!.mask(occCrop)
            val region = try { regionFuture?.get() } catch (_: Exception) { null }
            if (region != null && region.size == mask.size) {
                for (i in mask.indices) if (region[i] < mask[i]) mask[i] = region[i]
            }
            Pair(mask, System.nanoTime() - start)
        }

        var occFuture: java.util.concurrent.Future<Pair<FloatArray, Long>>? = null
        var occ: FloatArray? = null
        var occSeqNs = 0L
        if (occlusionEnabled && oc != null) {
            if (parallelOcc && reuse == null) {
                occFuture = occPool.submit(occTask)
            } else {
                val result = occTask.call()
                occ = result.first
                occNs += result.second
                occSeqNs = result.second
            }
        }

        val t1 = System.nanoTime()
        val swapped = if (reuse != null) reuse else runInference(sourceEmbedding, chw)

        if (occFuture != null) {
            try {
                val result = occFuture.get()
                occ = result.first
                occNs += result.second
            } catch (_: Exception) {
                occ = null
            }
        }

        if (prevCrop != null && prevCrop.size == swapped.size) {
            val currentWeight = if (occlusionEnabled && occ != null) max(blend, 0.75f) else blend
            val previousWeight = 1f - currentWeight
            for (i in swapped.indices) swapped[i] = swapped[i] * currentWeight + prevCrop[i] * previousWeight
        }

        val maskBytes = occ?.let { mask -> ByteArray(mask.size) { i -> (mask[i].coerceIn(0f, 1f) * 255f).roundToInt().toByte() } }
        val cache = PreparedFaceCache(
            size = size,
            targetHwc = targetHwc,
            affine = floatArrayOf(aff.a, aff.b, aff.tx, aff.ty),
            occlusionMask = maskBytes,
            selfKps = face.kps.copyOf(),
            othersKps = others.map { it.kps.copyOf() },
            gate = gate.coerceIn(0f, 1f)
        )

        val t2 = System.nanoTime()
        pasteBack(frame, out, aff, inv, swapped, occ, face.kps, others, gate)
        val t3 = System.nanoTime()
        warpNs += (t1 - t0) - occSeqNs
        inferNs += t2 - t1
        pasteNs += t3 - t2
        calls++
        return SwapFaceOutput(swapped, cache)
    }

    /** 二次换脸：直接用缓存的人脸输入、对齐矩阵和遮挡蒙版，只重新运行身份条件换脸推理。 */
    fun swapPreparedFace(
        frame: Frame,
        out: IntArray,
        cache: PreparedFaceCache,
        sourceEmbedding: FloatArray,
        prevCrop: FloatArray? = null,
        blend: Float = 0.85f,
        reuse: FloatArray? = null
    ): FloatArray {
        require(cache.size == size) { "缓存的人脸尺寸与当前换脸模型不一致" }
        val t0 = System.nanoTime()
        val chw = if (reuse == null) preprocess(cache.targetHwc) else null
        val t1 = System.nanoTime()
        val swapped = reuse ?: runInference(sourceEmbedding, chw!!)
        if (prevCrop != null && prevCrop.size == swapped.size) {
            val currentWeight = if (occlusionEnabled && cache.occlusionMask != null) max(blend, 0.75f) else blend
            val previousWeight = 1f - currentWeight
            for (i in swapped.indices) swapped[i] = swapped[i] * currentWeight + prevCrop[i] * previousWeight
        }
        val occ = cache.occlusionMask?.let { bytes -> FloatArray(bytes.size) { i -> (bytes[i].toInt() and 0xFF) / 255f } }
        val a = cache.affine
        val aff = Affine(a[0], a[1], a[2], a[3])
        val inv = aff.inverse()
        val others = cache.othersKps.map { k -> DetectedFace(0f, 0f, 0f, 0f, 1f, k) }
        val t2 = System.nanoTime()
        pasteBack(frame, out, aff, inv, swapped, occ, cache.selfKps, others, cache.gate)
        val t3 = System.nanoTime()
        warpNs += t1 - t0
        inferNs += t2 - t1
        pasteNs += t3 - t2
        calls++
        return swapped
    }

    private fun preprocess(hwc: ByteArray): FloatArray {
        val plane = size * size
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            for (c in 0..2) {
                val pixel = (hwc[i * 3 + c].toInt() and 0xFF) / 255f
                out[c * plane + i] = when (spec.kind) {
                    SwapKind.INSWAPPER -> pixel
                    SwapKind.SIMSWAP -> (pixel - spec.mean[c]) / spec.std[c]
                    else -> (pixel * 255f - 127.5f) / 127.5f
                }
            }
        }
        return out
    }

    /** 同一身份/相邻姿态桶复用 source Tensor，避免每帧反复创建固定的 1x512 输入。 */
    private fun sourceTensor(embedding: FloatArray): OnnxTensor {
        val vector = sourceVector(embedding)
        if (lastSourceVector === vector && cachedSourceTensor != null) return cachedSourceTensor!!
        runCatching { cachedSourceTensor?.close() }
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(vector), longArrayOf(1, 512))
        lastSourceVector = vector
        cachedSourceTensor = tensor
        return tensor
    }

    private fun runInference(sourceEmbedding: FloatArray, chw: FloatArray): FloatArray {
        val swapped = FloatArray(size * size * 3)
        val targetTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), longArrayOf(1, 3, size.toLong(), size.toLong()))
        try {
            val sourceTensor = sourceTensor(sourceEmbedding)
            val result = session.run(mapOf(sourceName to sourceTensor, targetName to targetTensor))
            try {
                val tensor = result[0] as OnnxTensor
                val fb = tensor.floatBuffer
                val values = FloatArray(fb.remaining())
                fb.get(values)
                val plane = size * size
                if (spec.kind == SwapKind.INSWAPPER || spec.kind == SwapKind.SIMSWAP) {
                    var minV = Float.MAX_VALUE
                    if (spec.kind == SwapKind.SIMSWAP) for (v in values) if (v < minV) minV = v
                    val signed = spec.kind == SwapKind.SIMSWAP && minV < -0.2f
                    if (signed) {
                        for (i in 0 until plane) for (c in 0..2) {
                            swapped[i * 3 + c] = (values[c * plane + i].coerceIn(-1f, 1f) + 1f) * 127.5f
                        }
                    } else {
                        for (i in 0 until plane) for (c in 0..2) {
                            swapped[i * 3 + c] = values[c * plane + i].coerceIn(0f, 1f) * 255f
                        }
                    }
                } else {
                    for (i in 0 until plane) for (c in 0..2) {
                        swapped[i * 3 + c] = (values[c * plane + i].coerceIn(-1f, 1f) + 1f) * 127.5f
                    }
                }
            } finally {
                result.close()
            }
        } finally {
            targetTensor.close()
        }
        return swapped
    }

    /** 侧脸时降低远侧眼睛权重；避免被遮住的眼睛把裁剪框拉偏。 */
    private fun alignmentWeights(kps: FloatArray): FloatArray {
        val weights = floatArrayOf(1f, 1f, 0.9f, 0.35f, 0.35f)
        val yaw = FacePose.yawSigned(kps)
        if (yaw.isFinite() && kotlin.math.abs(yaw) in 0.22f..1.5f) {
            // 鼻尖偏向哪一侧，就优先使用对应侧的眼睛，远侧眼睛只作为弱约束。
            if (yaw < 0f) weights[1] = 0.18f else weights[0] = 0.18f
        }
        return weights
    }

    private fun pasteBack(
        frame: Frame,
        out: IntArray,
        aff: Affine,
        inv: Affine,
        swapped: FloatArray,
        occ: FloatArray?,
        selfKps: FloatArray,
        others: List<DetectedFace>,
        gate: Float
    ) {
        val w = frame.width
        val h = frame.height
        val last = (size - 1).toFloat()
        val occScale = 256f / size
        val tc = FacePose.center(selfKps)
        val tr = max(FacePose.radius(selfKps), 1f)
        val n = others.size
        val ocx = FloatArray(n)
        val ocy = FloatArray(n)
        val orad = FloatArray(n)
        for (i in 0 until n) {
            val center = FacePose.center(others[i].kps)
            ocx[i] = center[0]
            ocy[i] = center[1]
            orad[i] = max(FacePose.radius(others[i].kps), 1f)
        }

        val cx = floatArrayOf(inv.x(0f, 0f), inv.x(last, 0f), inv.x(0f, last), inv.x(last, last))
        val cy = floatArrayOf(inv.y(0f, 0f), inv.y(last, 0f), inv.y(0f, last), inv.y(last, last))
        val x0 = max(0, floor(cx.min()).toInt())
        val x1 = min(w - 1, ceil(cx.max()).toInt())
        val y0 = max(0, floor(cy.min()).toInt())
        val y1 = min(h - 1, ceil(cy.max()).toInt())

        for (y in y0..y1) {
            for (x in x0..x1) {
                val u = aff.x(x.toFloat(), y.toFloat())
                val v = aff.y(x.toFloat(), y.toFloat())
                if (u < 0f || v < 0f || u > last || v > last) continue
                val ux = floor(u).toInt()
                val vy = floor(v).toInt()
                val ux1 = min(ux + 1, size - 1)
                val vy1 = min(vy + 1, size - 1)
                val fx = u - ux
                val fy = v - vy

                var weight = featherMask(u, v)
                if (occ != null && weight > 0f) {
                    val ou = ((u + 0.5f) * occScale - 0.5f).coerceIn(0f, 255f)
                    val ov = ((v + 0.5f) * occScale - 0.5f).coerceIn(0f, 255f)
                    val oxi = ou.toInt()
                    val oyi = ov.toInt()
                    val oxj = min(oxi + 1, 255)
                    val oyj = min(oyi + 1, 255)
                    val ofx = ou - oxi
                    val ofy = ov - oyi
                    val o00 = occ[oyi * 256 + oxi]
                    val o10 = occ[oyi * 256 + oxj]
                    val o01 = occ[oyj * 256 + oxi]
                    val o11 = occ[oyj * 256 + oxj]
                    val top = o00 + (o10 - o00) * ofx
                    val bottom = o01 + (o11 - o01) * ofx
                    val maskWeight = (top + (bottom - top) * ofy).coerceIn(0f, 1f)
                    // 被判为遮挡的地方完全保留原图，不再留 15% 的换脸透出（那就是半透明穿模）
                    weight = if (maskWeight <= 0.02f) 0f else min(weight, maskWeight)
                }
                if (weight > 0f && n > 0) {
                    val tdx = x - tc[0]
                    val tdy = y - tc[1]
                    val dT = sqrt(tdx * tdx + tdy * tdy) / tr
                    for (i in 0 until n) {
                        val odx = x - ocx[i]
                        val ody = y - ocy[i]
                        val dO = sqrt(odx * odx + ody * ody) / orad[i]
                        weight *= ((dO - dT) / 0.3f).coerceIn(0f, 1f)
                        if (weight <= 0f) break
                    }
                }
                weight *= gate
                if (weight <= 0f) continue

                val original = out[y * w + x]
                var rgb = 0
                for (c in 0..2) {
                    val s00 = swapped[(vy * size + ux) * 3 + c]
                    val s10 = swapped[(vy * size + ux1) * 3 + c]
                    val s01 = swapped[(vy1 * size + ux) * 3 + c]
                    val s11 = swapped[(vy1 * size + ux1) * 3 + c]
                    val top = s00 + (s10 - s00) * fx
                    val bottom = s01 + (s11 - s01) * fx
                    val swappedValue = top + (bottom - top) * fy
                    val shift = 16 - 8 * c
                    val originalValue = ((original shr shift) and 0xFF).toFloat()
                    val mixed = (originalValue + (swappedValue - originalValue) * weight).toInt().coerceIn(0, 255)
                    rgb = rgb or (mixed shl shift)
                }
                out[y * w + x] = (0xFF shl 24) or rgb
            }
        }
    }

    private fun featherMask(u: Float, v: Float): Float {
        val last = (size - 1).toFloat()
        val k = size / 256f
        val d = min(min(u, last - u), min(v, last - v)) / k
        val t = ((d - 6f) / 26f).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    fun close() {
        occPool.shutdownNow()
        parserPool.shutdownNow()
        runCatching { cachedSourceTensor?.close() }
        cachedSourceTensor = null
        session.close()
    }
}
