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
    private val session = Ort.session(env, modelPath)

    // 对齐时各关键点的权重：左眼、右眼、鼻尖、左嘴角、右嘴角。
    // 正脸时嘴角会随表情、说话、嘴里有东西而移动，权重调低（0.4），裁剪就不会跟着嘴角晃；
    // 低头/仰头时“眼到嘴”的距离被压缩，嘴角权重太低会让换上去的嘴落在真嘴旁边（出现两个嘴），
    // 所以俯仰偏离越大，嘴角权重越往 1.0 提。
    private fun alignmentWeights(kps: FloatArray): FloatArray {
        val pd = FacePose.pitchDeviation(kps)
        val t = if (pd.isFinite() && pd < 5f) ((pd - 0.08f) / 0.25f).coerceIn(0f, 1f) else 0f
        val m = 0.4f + 0.6f * t
        return floatArrayOf(1f, 1f, 1f, m, m)
    }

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
    ): FloatArray {
        val t0 = System.nanoTime()
        val aff = Align.estimate(face.kps, spec.template, size, alignmentWeights(face.kps))
        val inv = aff.inverse()
        val oc = occluder
        val needOcclusion = occlusionEnabled && oc != null

        // 复用帧不再送入换脸网络，因此不必生成 128/256 输入张量，也不必做 CHW 转换。
        // 但遮挡保护仍然需要当前帧的 256 裁剪图，不能跳过嘴部/食物遮罩。
        val cropForSwap = if (reuse == null || (needOcclusion && size == 256)) {
            Align.warp(frame, inv, size)
        } else null
        val chw = if (reuse == null) {
            val crop = cropForSwap ?: Align.warp(frame, inv, size)
            when (spec.kind) {
                SwapKind.INSWAPPER -> Align.toCHW01(crop, size)
                SwapKind.SIMSWAP -> Align.toCHWMeanStd(crop, size, spec.mean, spec.std)
                else -> Align.toCHW(crop, size)
            }
        } else null
        val occCrop: FloatArray? = if (needOcclusion) {
            if (size == 256) {
                cropForSwap ?: Align.warp(frame, inv, 256)
            } else {
                Align.warp(frame, Align.estimate(face.kps, spec.template, 256, alignmentWeights(face.kps)).inverse(), 256)
            }
        } else null
        val occTask = java.util.concurrent.Callable<Pair<FloatArray, Long>> {
            val start = System.nanoTime()
            val rp = regionParser
            val currentOccCrop = occCrop ?: throw IllegalStateException("遮挡裁剪图未生成")
            val regionFuture = if (rp != null) parserPool.submit(java.util.concurrent.Callable { rp.mask(currentOccCrop) }) else null
            val mask = oc!!.mask(currentOccCrop)
            // 脸部区域遮罩：嘴里面（食物/牙齿/舌头）、眼镜、头发保留原图，两个遮罩取较小值
            val region = try {
                regionFuture?.get()
            } catch (_: Exception) {
                null
            }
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

        val swapped: FloatArray
        val t1 = System.nanoTime()
        if (reuse != null) {
            swapped = reuse
        } else {
            swapped = FloatArray(size * size * 3)
            val targetInput = chw ?: throw IllegalStateException("换脸输入张量未生成")
            val targetTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(targetInput), longArrayOf(1, 3, size.toLong(), size.toLong()))
            val sourceTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(sourceVector(sourceEmbedding)), longArrayOf(1, 512))
            val result = session.run(mapOf(sourceName to sourceTensor, targetName to targetTensor))
            try {
                val tensor = result[0] as OnnxTensor
                val fb = tensor.floatBuffer
                val values = FloatArray(fb.remaining())
                fb.get(values)
                val plane = size * size
                if (spec.kind == SwapKind.INSWAPPER || spec.kind == SwapKind.SIMSWAP) {
                    // 输出范围 0..1（FaceFusion 的 SimSwap/InSwapper 都这样）
                    // SimSwap 额外自动检测：若出现明显负值，说明是 [-1,1] 范围，换算回来
                    var minV = Float.MAX_VALUE
                    if (spec.kind == SwapKind.SIMSWAP) for (v in values) if (v < minV) minV = v
                    val signed = spec.kind == SwapKind.SIMSWAP && minV < -0.2f
                    if (signed) {
                        for (i in 0 until plane) {
                            for (c in 0..2) swapped[i * 3 + c] = (values[c * plane + i].coerceIn(-1f, 1f) + 1f) * 127.5f
                        }
                    } else {
                        for (i in 0 until plane) {
                            for (c in 0..2) swapped[i * 3 + c] = values[c * plane + i].coerceIn(0f, 1f) * 255f
                        }
                    }
                } else {
                    for (i in 0 until plane) {
                        for (c in 0..2) swapped[i * 3 + c] = (values[c * plane + i].coerceIn(-1f, 1f) + 1f) * 127.5f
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
            val currentWeight = if (occlusionEnabled && occ != null) max(blend, 0.75f) else blend
            val previousWeight = 1f - currentWeight
            for (i in swapped.indices) swapped[i] = swapped[i] * currentWeight + prevCrop[i] * previousWeight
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
        session.close()
    }
}
