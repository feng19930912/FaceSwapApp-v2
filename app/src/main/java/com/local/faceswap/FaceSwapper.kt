package com.local.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class FaceSwapper(
    private val env: OrtEnvironment,
    modelPath: String,
    useNnapi: Boolean = false,
    private val spec: SwapModelSpec = SwapModels.DEFAULT
) {
    private val session = env.createSession(modelPath, Ort.options(useNnapi))

    // 对齐关键点权重：适应 224 分辨率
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

    private val sourceName: String
    private val targetName: String
    private val size = spec.size

    init {
        val names = session.inputNames.toList()
        sourceName = names.firstOrNull { it.contains("source", ignoreCase = true) || it.contains("id", ignoreCase = true) } ?: names[0]
        targetName = names.firstOrNull { it.contains("target", ignoreCase = true) || it.contains("image", ignoreCase = true) } ?: names[1]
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
    ): FloatArray {
        val t0 = System.nanoTime()
        val arcfaceTemplate = if (size == 224) Align.ARCFACE_128 else Align.ARCFACE_128
        val aff = Align.estimate(face.kps, arcfaceTemplate, size, ALIGN_WEIGHTS)
        val inv = aff.inverse()
        val crop = Align.warp(frame, inv, size)
        
        // SimSwap 使用 [-1, 1] 归一化通道 (CHW)，InSwapper 使用 [0, 1]
        val chw = if (spec.kind == SwapKind.INSWAPPER) Align.toCHW01(crop, size) else Align.toCHW(crop, size)
        
        val oc = occluder
        val occCrop: FloatArray = if (occlusionEnabled && oc != null && size != 256) {
            Align.warp(frame, Align.estimate(face.kps, Align.ARCFACE_128, 256, ALIGN_WEIGHTS).inverse(), 256)
        } else crop

        val occTask = java.util.concurrent.Callable<Pair<FloatArray, Long>> {
            val start = System.nanoTime()
            val mask = oc!!.mask(occCrop)
            val region = regionParser?.mask(occCrop)
            if (region != null && region.size == mask.size) {
                for (i in mask.indices) {
                    if (region[i] < mask[i]) mask[i] = region[i]
                }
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

        val swapped: FloatArray
        val t1 = System.nanoTime()
        if (reuse != null) {
            swapped = reuse
        } else {
            swapped = FloatArray(size * size * 3)
            val targetTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), longArrayOf(1, 3, size.toLong(), size.toLong()))
            // SimSwap 直接传入 512 维 ArcFace 向量，无需 emap 矩阵转换
            val sourceTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(sourceEmbedding), longArrayOf(1, 512))
            val result = session.run(mapOf(sourceName to sourceTensor, targetName to targetTensor))
            try {
                val tensor = result[0] as OnnxTensor
                val fb = tensor.floatBuffer
                val values = FloatArray(fb.remaining())
                fb.get(values)
                val plane = size * size
                if (spec.kind == SwapKind.INSWAPPER) {
                    for (i in 0 until plane) {
                        for (c in 0..2) swapped[i * 3 + c] = values[c * plane + i].coerceIn(0f, 1f) * 255f
                    }
                } else {
                    // SimSwap 输出区间通常为 [-1, 1]，映射回 [0, 255]
                    for (i in 0 until plane) {
                        for (c in 0..2) {
                            val v = values[c * plane + i].coerceIn(-1f, 1f)
                            swapped[i * 3 + c] = ((v + 1f) * 127.5f).coerceIn(0f, 255f)
                        }
                    }
                }
            } finally {
                result.close()
                sourceTensor.close()
                targetTensor.close()
            }
        }

        if (occFuture != null) {
            try {
                val result = occFuture.get()
                occ = result.first
                occNs += result.second
            } catch (_: Exception) {
                occ = null
            }
        }

        if (reuse == null && prevCrop != null && prevCrop.size == swapped.size) {
            for (i in swapped.indices) {
                swapped[i] = swapped[i] * blend + prevCrop[i] * (1f - blend)
            }
        }

        val t2 = System.nanoTime()
        pasteBack(frame, out, aff, inv, swapped, occ, face.kps, others, gate)
        val t3 = System.nanoTime()
        warpNs += (t1 - t0) - occSeqNs
        inferNs += t2 - t1
        pasteNs += t3 - t2
        calls++
        return swapped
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
                    weight *= maskWeight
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
        val t = ((d - 4f) / 20f).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    fun close() {
        session.close()
    }
}
