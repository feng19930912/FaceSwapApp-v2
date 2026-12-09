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

    /** 手机上放“NPU 编译缓存”的目录（由 MainActivity 启动时设置）。 */
    @Volatile
    var cacheDir: java.io.File? = null

    /** 总开关：true 时所有模型优先用高通 NPU，失败自动退回 CPU。 */
    @Volatile
    var npuEnabled: Boolean = true

    /** 每个模型实际跑在哪（NPU / CPU），给界面显示用。 */
    val report: MutableList<String> = java.util.Collections.synchronizedList(ArrayList<String>())

    /** 只用 NPU 建会话，失败直接抛异常（测速用）。第一次会编译并把结果存到缓存，之后直接读缓存。 */
    fun npuSession(env: ai.onnxruntime.OrtEnvironment, model: java.io.File, threads: Int = 6): OrtSession {
        val dir = cacheDir ?: model.parentFile
        val tag = "${model.nameWithoutExtension}_${model.length()}_${model.lastModified() / 1000}"
        val ctx = java.io.File(dir, "$tag.ctx.onnx")
        if (ctx.isFile) {
            try {
                return env.createSession(ctx.absolutePath, options(false, threads, false, true))
            } catch (e: Throwable) {
                // 缓存坏了：删掉重新编译
                ctx.delete()
            }
        }
        val opts = options(false, threads, false, true)
        // NPU 不接受动态形状：把“批大小”这类动态维度固定成 1
        for (n in OnnxInitializer.dynamicBatchNames(model)) {
            try {
                opts.setSymbolicDimensionValue(n, 1L)
            } catch (_: Throwable) {
            }
        }
        opts.addConfigEntry("ep.context_enable", "1")
        opts.addConfigEntry("ep.context_embed_mode", "0")
        opts.addConfigEntry("ep.context_file_path", ctx.absolutePath)
        return env.createSession(model.absolutePath, opts)
    }

    // ---- 防崩溃：NPU 编译某个模型时如果整个 App 闪退（Java 捕获不了），下次启动就把它记进黑名单，固定用 CPU ----
    private val blacklist: MutableSet<String> = java.util.Collections.synchronizedSet(HashSet<String>())

    private fun markerFile() = cacheDir?.let { java.io.File(it, "compiling.txt") }
    private fun blacklistFile() = cacheDir?.let { java.io.File(it, "npu_blacklist.txt") }

    // ---- 启动记录：闪退是 Java 捕获不了的，所以每一步都先写到文件里，下次启动时显示给你看 ----
    private fun logFile() = cacheDir?.let { java.io.File(it, "boot.log") }
    private fun loadingFlag() = cacheDir?.let { java.io.File(it, "loading.flag") }

    fun bootLog(msg: String) {
        try {
            val t = java.text.SimpleDateFormat("HH:mm:ss.SSS", java.util.Locale.US).format(java.util.Date())
            logFile()?.appendText("$t $msg\n")
        } catch (_: Throwable) {
        }
    }

    /** 开始加载模型时调用：留下一个标记，正常加载完会擦掉。下次启动如果标记还在，说明上次加载时闪退了。 */
    fun startLoading() {
        try {
            loadingFlag()?.writeText("1")
        } catch (_: Throwable) {
        }
        bootLog("—— 开始加载模型 ——")
    }

    fun finishLoading() {
        try {
            loadingFlag()?.delete()
        } catch (_: Throwable) {
        }
        bootLog("—— 加载结束 ——")
    }

    fun previousRunCrashed(): Boolean = loadingFlag()?.isFile == true

    fun tailLog(n: Int): String = try {
        logFile()?.takeIf { it.isFile }?.readLines()?.takeLast(n)?.joinToString("\n") ?: "（没有记录）"
    } catch (_: Throwable) {
        "（读取记录失败）"
    }

    fun resetLog() {
        try {
            loadingFlag()?.delete()
            logFile()?.delete()
        } catch (_: Throwable) {
        }
    }

    /** 启动时调用一次（在 cacheDir 设置之后、加载任何模型之前）。 */
    fun recoverFromCrash() {
        try {
            val bf = blacklistFile()
            val mf = markerFile()
            if (bf != null && bf.isFile) blacklist.addAll(bf.readLines().filter { it.isNotBlank() })
            if (mf != null && mf.isFile) {
                val key = mf.readText().trim()
                if (key.isNotEmpty() && blacklist.add(key)) bf?.appendText(key + "\n")
                mf.delete()
            }
        } catch (_: Throwable) {
        }
    }

    /** 正常使用：优先 NPU，不行就退回 CPU，并记录结果。 */
    fun session(env: ai.onnxruntime.OrtEnvironment, modelPath: String, threads: Int = 6): OrtSession {
        val f = java.io.File(modelPath)
        if (npuEnabled) {
            val key = "${f.name}_${f.length()}"
            bootLog("加载 ${f.name}（${f.length() / 1_000_000}MB）…")
            if (key in blacklist) {
                report.add("${f.name}：上次在 NPU 上闪退过，固定用 CPU")
            } else {
                try {
                    try {
                        markerFile()?.writeText(key)
                    } catch (_: Throwable) {
                    }
                    val s = npuSession(env, f, threads)
                    bootLog("${f.name} → NPU 成功")
                    report.add("${f.name}：NPU")
                    return s
                } catch (e: Throwable) {
                    bootLog("${f.name} → NPU 失败：${e.message?.take(60)}")
                    report.add("${f.name}：NPU 失败，改用 CPU（${e.javaClass.simpleName}: ${e.message?.take(80)}）")
                } finally {
                    try {
                        markerFile()?.delete()
                    } catch (_: Throwable) {
                    }
                }
            }
        } else {
            report.add("${f.name}：CPU")
        }
        bootLog("${f.name} → 用 CPU 加载")
        val cpu = env.createSession(modelPath, options(false, threads))
        bootLog("${f.name} → CPU 加载完成")
        return cpu
    }
}
