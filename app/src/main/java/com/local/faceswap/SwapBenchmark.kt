package com.local.faceswap

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.FloatBuffer
import kotlin.random.Random

/** 测一下所选换脸模型在 CPU 和 NPU/GPU 下，单次推理各要多久。用随机数据，不需要照片或视频。 */
object SwapBenchmark {
    class Result(val loadSeconds: Double, val avgMs: Double, val firstMs: Double)

    fun run(
        env: OrtEnvironment,
        modelPath: String,
        spec: SwapModelSpec,
        nnapi: Boolean,
        runs: Int = 4,
        threads: Int = 6,
        cpuDisabled: Boolean = false,
        qnn: Boolean = false
    ): Result {
        val t0 = System.nanoTime()
        val session = if (qnn) Ort.npuSession(env, java.io.File(modelPath), threads)
            else env.createSession(modelPath, Ort.options(nnapi, threads, cpuDisabled, qnn))
        try {
            val loadS = (System.nanoTime() - t0) / 1e9
            val names = session.inputNames.toList()
            val sourceName = names.firstOrNull { it.contains("source", ignoreCase = true) } ?: names[0]
            val targetName = names.firstOrNull { it.contains("target", ignoreCase = true) } ?: names[1]
            val rnd = Random(1)
            val size = spec.size
            var first = 0.0
            var total = 0.0
            for (i in 0 until runs) {
                val src = FloatArray(512) { (rnd.nextFloat() - 0.5f) * 0.1f }
                val tgt = FloatArray(3 * size * size) { rnd.nextFloat() }
                val st = OnnxTensor.createTensor(env, FloatBuffer.wrap(src), longArrayOf(1, 512))
                val tt = OnnxTensor.createTensor(env, FloatBuffer.wrap(tgt), longArrayOf(1, 3, size.toLong(), size.toLong()))
                val s = System.nanoTime()
                val res = session.run(mapOf(sourceName to st, targetName to tt))
                val ms = (System.nanoTime() - s) / 1e6
                res.close()
                st.close()
                tt.close()
                if (i == 0) first = ms else total += ms // 第一次包含预热，不计入平均
            }
            return Result(loadS, total / (runs - 1), first)
        } finally {
            session.close()
        }
    }
}
