package com.local.faceswap

import ai.onnxruntime.OrtSession
import android.graphics.Bitmap

/** 一张图的像素缓存（ARGB），处理全程在这上面做，不依赖 OpenCV。 */
class Frame(val width: Int, val height: Int, val px: IntArray) {
    companion object {
        fun from(bmp: Bitmap): Frame {
            val px = IntArray(bmp.width * bmp.height)
            bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
            return Frame(bmp.width, bmp.height, px)
        }
    }
}

/** 检测到的一张人脸：框 + 置信度 + 5 个关键点（左眼、右眼、鼻尖、左嘴角、右嘴角）。 */
class DetectedFace(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val score: Float,
    val kps: FloatArray
) {
    val area: Float get() = (x2 - x1) * (y2 - y1)
}

object Ort {
    /**
     * nnapi=true 时让手机的 NPU/GPU 参与计算（FP16）。可能更快，也可能某些算子不支持而变慢或出错，
     * 所以只给换脸模型用，并且默认关闭，由界面上的开关控制。
     */
    fun options(
        nnapi: Boolean = false,
        threads: Int = 6,
        cpuDisabled: Boolean = false,
        qnn: Boolean = false
    ): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(threads)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        if (qnn) {
            // 高通 NPU（HTP）。fp32 模型按 fp16 精度跑；NPU 不支持的算子自动退回 CPU。
            // 这里故意不 try/catch：失败要把原因报出来，测速界面会显示
            addQnn(
                mapOf(
                    "backend_type" to "htp",
                    "htp_performance_mode" to "burst",
                    "enable_htp_fp16_precision" to "1"
                )
            )
        }
        if (nnapi) {
            try {
                val flags = java.util.EnumSet.of(ai.onnxruntime.providers.NNAPIFlags.USE_FP16)
                // cpuDisabled：只允许 NPU/GPU 等加速器，不让 NNAPI 退回它自带的（很慢的）CPU 实现
                if (cpuDisabled) flags.add(ai.onnxruntime.providers.NNAPIFlags.CPU_DISABLED)
                addNnapi(flags)
            } catch (e: Exception) {
                // 这台手机/这个版本不支持就退回 CPU
            }
        }
    }
}
