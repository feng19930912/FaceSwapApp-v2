package com.local.faceswap

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import java.io.File

object ModelStore {
    class Spec(
        val name: String,
        val repo: String,
        val minBytes: Long,
        val required: Boolean,
        val label: String,
        /** 远程仓库里的文件名（和本地保存名不同时才需要填）。 */
        val remote: String = name
    ) {
        val sizeHintMb: Int get() = (minBytes / 1_000_000).toInt()
    }

    val COMMON = listOf(
        Spec("det_10g.onnx", "maze/faceX", 10_000_000L, true, "人脸检测"),
        Spec("w600k_r50.onnx", "maze/faceX", 100_000_000L, true, "人脸识别"),
        Spec("xseg_1.onnx", "facefusion/models-3.1.0", 50_000_000L, false, "遮挡分割"),
        Spec("2dfan4.onnx", "facefusion/models-3.0.0", 50_000_000L, false, "高精度关键点"),
        // 官方文件名是 bisenet_resnet_34.onnx（约94MB），本地统一存成 bisenet.onnx；resnet_18 导入后也行
        Spec("bisenet.onnx", "facefusion/models-3.0.0", 10_000_000L, false, "脸部区域分割（嘴里有东西时保留原图）",
            remote = "bisenet_resnet_34.onnx")
    )

    /** SimSwap 专用：把 w600k_r50 的身份向量转成 SimSwap 能用的向量（约21MB）。 */
    val CONVERTER = Spec("arcface_converter_simswap.onnx", "facefusion/models-3.0.0", 15_000_000L, true, "SimSwap 身份转换")

    fun swapSpec(m: SwapModelSpec) = Spec(m.file, m.repo, m.minBytes, true, "换脸 ${m.id}")

    private fun allSpecs(): List<Spec> = COMMON + CONVERTER + SwapModels.ALL.map { swapSpec(it) }

    private fun specsFor(swap: SwapModelSpec): List<Spec> =
        COMMON + swapSpec(swap) + (if (swap.kind == SwapKind.SIMSWAP) listOf(CONVERTER) else emptyList())

    class Models(
        val detector: File,
        val arcface: File,
        val swapper: File,
        val swap: SwapModelSpec,
        val occluder: File?,
        val landmarker: File?,
        val parser: File? = null,
        val converter: File? = null
    ) {
        val swapperName: String get() = swap.id
    }

    class MissingModelsException(val missing: List<Spec>) : Exception("缺少模型")

    fun dir(context: Context): File = File(context.filesDir, "models").apply { mkdirs() }

    private fun valid(f: File, spec: Spec) = f.isFile && f.length() >= spec.minBytes

    fun isInstalled(context: Context, m: SwapModelSpec): Boolean {
        val d = dir(context)
        val s = swapSpec(m)
        if (!valid(File(d, s.name), s)) return false
        return m.kind != SwapKind.SIMSWAP || valid(File(d, CONVERTER.name), CONVERTER)
    }

    fun missing(context: Context, swap: SwapModelSpec): List<Spec> {
        val d = dir(context)
        return specsFor(swap).filter { !valid(File(d, it.name), it) }
    }

    fun prepare(context: Context, swap: SwapModelSpec): Models {
        val d = dir(context)
        d.listFiles()?.forEach { if (it.name.endsWith(".tmp")) it.delete() }
        val miss = missing(context, swap).filter { it.required }
        if (miss.isNotEmpty()) throw MissingModelsException(miss)

        fun optional(name: String): File? {
            val s = COMMON.first { it.name == name }
            return File(d, s.name).takeIf { valid(it, s) }
        }
        return Models(
            File(d, "det_10g.onnx"),
            File(d, "w600k_r50.onnx"),
            File(d, swap.file),
            swap,
            optional("xseg_1.onnx"),
            optional("2dfan4.onnx"),
            optional("bisenet.onnx"),
            if (swap.kind == SwapKind.SIMSWAP) File(d, CONVERTER.name) else null
        )
    }

    fun targetNameFor(displayName: String): String? {
        val n = displayName.lowercase()
        return when {
            n.contains("converter") && n.contains("simswap") -> CONVERTER.name
            n.contains("simswap_224") || n.contains("mbf") -> null
            n.contains("simswap") -> "simswap_256.onnx"
            n.contains("det_10g") -> "det_10g.onnx"
            n.contains("w600k") -> "w600k_r50.onnx"
            n.contains("xseg") -> "xseg_1.onnx"
            n.contains("2dfan4") -> "2dfan4.onnx"
            n.contains("bisenet") -> "bisenet.onnx"
            n.contains("inswapper") -> if (n.contains("fp16")) "inswapper_128_fp16.onnx" else "inswapper_128.onnx"
            n.contains("hyperswap") -> {
                val m = Regex("hyperswap_?(1[abc])").find(n)
                "hyperswap_${m?.groupValues?.get(1) ?: "1a"}_256.onnx"
            }
            else -> null
        }
    }

    fun importFiles(context: Context, uris: List<Uri>): List<String> {
        val d = dir(context)
        val report = ArrayList<String>()
        for (uri in uris) {
            var display = uri.lastPathSegment ?: "未知文件"
            try {
                context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                    if (c.moveToFirst()) display = c.getString(0) ?: display
                }
                val targetName = targetNameFor(display)
                val spec = allSpecs().firstOrNull { it.name == targetName }
                if (targetName == null || spec == null) {
                    report.add("跳过 $display（不是本应用用的模型）")
                    continue
                }
                val tmp = File(d, "$targetName.tmp")
                context.contentResolver.openInputStream(uri)!!.use { input ->
                    tmp.outputStream().use { output -> input.copyTo(output, 1 shl 20) }
                }
                if (tmp.length() < spec.minBytes) {
                    val got = tmp.length() / 1_000_000
                    tmp.delete()
                    report.add("$display 太小（${got}MB），应该是没下完整，已丢弃")
                    continue
                }
                val target = File(d, targetName)
                if (target.exists()) target.delete()
                if (!tmp.renameTo(target)) throw IllegalStateException("写入失败")
                report.add("已导入 $targetName")
            } catch (e: Throwable) {
                report.add("导入 $display 失败：${e.message}")
            }
        }
        return report
    }
}
