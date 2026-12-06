package com.local.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * HyperSwap 256：输入 目标脸裁剪(256x256) + 源身份向量(512)，输出换好的 256x256 人脸。
 * 这里负责：对齐裁剪 -> 推理 -> 羽化遮罩贴回原图。
 */
class FaceSwapper(
    private val env: OrtEnvironment,
    modelPath: String,
    useNnapi: Boolean = false,
    private val spec: SwapModelSpec = SwapModels.DEFAULT
) {
    private val session = env.createSession(modelPath, Ort.options(useNnapi))

    // 分步耗时统计（纳秒累计），界面上显示平均值，方便判断慢在哪
    var warpNs = 0L
    var inferNs = 0L
    var pasteNs = 0L
    var occNs = 0L
    var calls = 0

    /** 遮挡分割模型（可选）。有它且开启时，手/眼镜等遮挡物处保留原图，不会被换上去的脸盖住。 */
    var occluder: FaceOccluder? = null
    var occlusionEnabled = true

    /**
     * 遮挡分割和换脸推理同时跑。换脸跑在 NPU/GPU 上时，遮挡模型用 CPU，两边互不抢，遮挡的耗时就被“藏”进换脸推理里。
     * 换脸也跑在 CPU 上时会抢核，所以只在 NPU 模式下开。
     */
    var parallelOcc = false
    private val occPool = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
        Thread(r, "occ-seg").apply { isDaemon = true }
    }

    private val sourceName: String
    private val targetName: String
    private val size = spec.size

    /** InSwapper 专用：512x512 的身份转换矩阵（模型文件里最后一个 initializer）。 */
    private val emap: FloatArray? = if (spec.kind == SwapKind.INSWAPPER) loadEmap(modelPath) else null
    private var lastSrcIn: FloatArray? = null
    private var lastSrcOut: FloatArray? = null

    init {
        val names = session.inputNames.toList()
        sourceName = names.firstOrNull { it.contains("source", ignoreCase = true) } ?: names[0]
        targetName = names.firstOrNull { it.contains("target", ignoreCase = true) } ?: names[1]
    }

    private fun loadEmap(path: String): FloatArray {
        val t = OnnxInitializer.readLast(java.io.File(path))
        if (t.data.size != 512 * 512) {
            throw IllegalStateException("InSwapper 的身份转换矩阵大小不对（${t.data.size}），这个模型文件可能不是 inswapper_128")
        }
        return t.data
    }

    /** 换脸模型要的身份向量：HyperSwap 直接用；InSwapper 要先乘 emap（e[1x512] · emap[512x512]）。 */
    private fun sourceVector(e: FloatArray): FloatArray {
        val m = emap ?: return e
        if (lastSrcIn === e) return lastSrcOut!!
        val out = FloatArray(512)
        for (i in 0 until 512) {
            val v = e[i]
            val row = i * 512
            for (j in 0 until 512) out[j] += v * m[row + j]
        }
        lastSrcIn = e
        lastSrcOut = out
        return out
    }

    /** 把 face 换成 sourceEmbedding 的身份，结果混合写进 out（out 与 frame.px 等大）。 */
    fun swapFace(
        frame: Frame,
        out: IntArray,
        face: DetectedFace,
        sourceEmbedding: FloatArray,
        others: List<DetectedFace> = emptyList(),
        gate: Float = 1f,
        prevCrop: FloatArray? = null,
        blend: Float = 0.7f,
        reuse: FloatArray? = null // 不为空 = 不跑换脸推理，直接把这张“已换好的脸”按当前帧的位置贴上去
    ): FloatArray {
        val t0 = System.nanoTime()
        val aff = Align.estimate(face.kps, Align.ARCFACE_128, size)
        val inv = aff.inverse()
        val crop = Align.warp(frame, inv, size)
        val chw = if (spec.kind == SwapKind.INSWAPPER) Align.toCHW01(crop, size) else Align.toCHW(crop, size)
        val oc = occluder
        // 遮挡分割固定用 256 的裁剪图；换脸模型不是 256（如 InSwapper 128）时单独裁一份
        val occCrop: FloatArray = if (occlusionEnabled && oc != null && size != 256) {
            Align.warp(frame, Align.estimate(face.kps, Align.ARCFACE_128, 256).inverse(), 256)
        } else crop
        val occTask = java.util.concurrent.Callable<Pair<FloatArray, Long>> {
            val s = System.nanoTime()
            val m = oc!!.mask(occCrop)
            Pair(m, System.nanoTime() - s)
        }
        var occFuture: java.util.concurrent.Future<Pair<FloatArray, Long>>? = null
        var occ: FloatArray? = null
        var occSeqNs = 0L
        if (occlusionEnabled && oc != null) {
            if (parallelOcc && reuse == null) {
                occFuture = occPool.submit(occTask)
            } else {
                val r = occTask.call()
                occ = r.first
                occNs += r.second
                occSeqNs = r.second
            }
        }

        val swapped: FloatArray
        val t1 = System.nanoTime()
        if (reuse != null) {
            swapped = reuse
        } else {
            swapped = FloatArray(size * size * 3)
            val targetTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), longArrayOf(1, 3, size.toLong(), size.toLong()))
            val sourceTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(sourceVector(sourceEmbedding)), longArrayOf(1, 512))
            val result = session.run(mapOf(sourceName to sourceTensor, targetName to targetTensor))
            try {
                val t = result[0] as OnnxTensor
                val fb = t.floatBuffer
                val arr = FloatArray(fb.remaining())
                fb.get(arr)
                val plane = size * size
                if (spec.kind == SwapKind.INSWAPPER) {
                    for (i in 0 until plane) {
                        for (c in 0..2) {
                            swapped[i * 3 + c] = arr[c * plane + i].coerceIn(0f, 1f) * 255f
                        }
                    }
                } else {
                    for (i in 0 until plane) {
                        for (c in 0..2) {
                            swapped[i * 3 + c] = (arr[c * plane + i].coerceIn(-1f, 1f) + 1f) * 127.5f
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
                val r = occFuture.get()
                occ = r.first
                occNs += r.second
            } catch (e: Exception) {
                occ = null // 遮挡分割出错就当没有遮挡，不影响换脸
            }
        }

        // 时间平滑：在“标准脸”空间里把本帧换脸结果和上一帧混合，减少闪烁和抖动
        if (reuse == null && prevCrop != null && prevCrop.size == swapped.size) {
            val keep = 1f - blend
            for (i in swapped.indices) swapped[i] = swapped[i] * blend + prevCrop[i] * keep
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

        // 多张脸挨得很近（接吻、贴脸）时，每个像素只归离它更近的那张脸：
        // 换脸只覆盖自己的地盘，不会盖到旁边那个人的脸上。
        val tc = FacePose.center(selfKps)
        val tr = max(FacePose.radius(selfKps), 1f)
        val n = others.size
        val ocx = FloatArray(n)
        val ocy = FloatArray(n)
        val orad = FloatArray(n)
        for (i in 0 until n) {
            val c = FacePose.center(others[i].kps)
            ocx[i] = c[0]
            ocy[i] = c[1]
            orad[i] = max(FacePose.radius(others[i].kps), 1f)
        }

        // 裁剪方块四个角映射回原图，得到要处理的包围盒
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

                // 最终权重 = 边缘羽化 与 遮挡遮罩 取较小者（和 FaceFusion 一样）
                var weight = featherMask(u, v)
                if (occ != null && weight > 0f) {
                    // 遮罩是 256 网格；换脸裁剪不是 256 时换算坐标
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
                    val ot = o00 + (o10 - o00) * ofx
                    val ob = o01 + (o11 - o01) * ofx
                    weight = min(weight, ot + (ob - ot) * ofy)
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

                val orig = out[y * w + x]
                var rgb = 0
                for (c in 0..2) {
                    val s00 = swapped[(vy * size + ux) * 3 + c]
                    val s10 = swapped[(vy * size + ux1) * 3 + c]
                    val s01 = swapped[(vy1 * size + ux) * 3 + c]
                    val s11 = swapped[(vy1 * size + ux1) * 3 + c]
                    val top = s00 + (s10 - s00) * fx
                    val bot = s01 + (s11 - s01) * fx
                    val sv = top + (bot - top) * fy
                    val shift = 16 - 8 * c
                    val ov = ((orig shr shift) and 0xFF).toFloat()
                    val mixed = (ov + (sv - ov) * weight).toInt().coerceIn(0, 255)
                    rgb = rgb or (mixed shl shift)
                }
                out[y * w + x] = (0xFF shl 24) or rgb
            }
        }
    }

    /** 离裁剪方块边缘越近越透明，边缘 ~6px 完全不换，再向内用 26px 平滑过渡。 */
    private fun featherMask(u: Float, v: Float): Float {
        val last = (size - 1).toFloat()
        val k = size / 256f // 羽化宽度按 256 像素的标准定义，其他尺寸等比缩放
        val d = min(min(u, last - u), min(v, last - v)) / k
        val t = ((d - 6f) / 26f).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    fun close() {
        occPool.shutdownNow()
        session.close()
    }
}
