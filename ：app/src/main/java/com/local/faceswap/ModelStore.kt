package com.local.faceswap

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import java.io.File

/**
 * 模型不打包进 APK（安装包只有几十 MB，覆盖安装不用重新下几百 MB）。
 * 模型放在应用私有目录 filesDir/models：
 *  - 覆盖安装（签名相同）时这个目录会保留，不用重新下载；
 *  - 缺的模型可以在应用里下载（走镜像、断点续传），或从手机里已有的 .onnx 文件导入；
 *  - 换脸模型可以在界面里切换，各个模型的文件互不影响。
 */
object ModelStore {
    class Spec(
        val name: String,
        val repo: String,       // huggingface 仓库路径
        val minBytes: Long,     // 小于这个大小视为不完整
        val required: Boolean,
        val label: String
    ) {
        val sizeHintMb: Int get() = (minBytes / 1_000_000).toInt()
    }

    /** 不管选哪个换脸模型都要用的几个模型。 */
    val COMMON = listOf(
        Spec("det_10g.onnx", "maze/faceX", 10_000_000L, true, "人脸检测"),
        Spec("w600k_r50.onnx", "maze/faceX", 100_000_000L, true, "人脸识别"),
        Spec("xseg_1.onnx", "facefusion/models-3.1.0", 50_000_000L, false, "遮挡分割"),
        Spec("2dfan4.onnx", "facefusion/models-3.0.0", 50_000_000L, false, "高精度关键点")
    )

    fun swapSpec(m: SwapModelSpec) = Spec(m.file, m.repo, m.minBytes, true, "换脸 ${m.id}")

    private fun allSpecs(): List<Spec> = COMMON + SwapModels.ALL.map { swapSpec(it) }

    class Models(
        val detector: File,
        val arcface: File,
        val swapper: File,
        val swap: SwapModelSpec,
        val occluder: File?,
        val landmarker: File?
    ) {
        val swapperName: String get() = swap.id
    }

    class MissingModelsException(val missing: List<Spec>) : Exception("缺少模型")

    fun dir(context: Context): File = File(context.filesDir, "models").apply { mkdirs() }

    private fun valid(f: File, spec: Spec) = f.isFile && f.length() >= spec.minBytes

    fun isInstalled(context: Context, m: SwapModelSpec): Boolean {
        val s = swapSpec(m)
        return valid(File(dir(context), s.name), s)
    }

    /** 还缺哪些模型（所选换脸模型 + 通用模型，必需和可选都算）。 */
    fun missing(context: Context, swap: SwapModelSpec): List<Spec> {
        val d = dir(context)
        val specs = COMMON + swapSpec(swap)
        return specs.filter { !valid(File(d, it.name), it) }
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
            optional("2dfan4.onnx")
        )
    }

    /** 按文件名猜这是哪个模型，返回应保存成的文件名；不认识返回 null。 */
    fun targetNameFor(displayName: String): String? {
        val n = displayName.lowercase()
        return when {
            n.contains("det_10g") -> "det_10g.onnx"
            n.contains("w600k") -> "w600k_r50.onnx"
            n.contains("xseg") -> "xseg_1.onnx"
            n.contains("2dfan4") -> "2dfan4.onnx"
            n.contains("inswapper") -> "inswapper_128_fp16.onnx"
            n.contains("hyperswap") -> {
                val m = Regex("hyperswap_?(1[abc])").find(n)
                "hyperswap_${m?.groupValues?.get(1) ?: "1a"}_256.onnx"
            }
            else -> null
        }
    }

    /** 从手机里选的 .onnx 文件导入。返回每个文件的处理结果文字。 */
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
