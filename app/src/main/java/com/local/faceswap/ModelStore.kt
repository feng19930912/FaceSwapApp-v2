package com.local.faceswap

import android.content.Context
import android.net.Uri
import java.io.File

object ModelStore {
    fun dir(context: Context): File {
        val d = File(context.filesDir, "models")
        if (!d.exists()) d.mkdirs()
        return d
    }

    fun isInstalled(context: Context, spec: SwapModelSpec): Boolean {
        val f = File(dir(context), spec.file)
        if (!f.exists()) return false
        return f.length() >= spec.minBytes
    }

    class MissingModelsException(val missing: List<SwapModelSpec>) : Exception("Missing models")

    fun prepare(context: Context, activeSwap: SwapModelSpec): ModelFiles {
        val d = dir(context)
        val missing = ArrayList<SwapModelSpec>()

        val swapper = File(d, activeSwap.file)
        if (!swapper.exists() || swapper.length() < activeSwap.minBytes) missing.add(activeSwap)

        // 自动容错：如果找不到标准名字，但目录下有其他大文件（大于 80MB），自动把第一个重命名为当前的 activeSwap.file
        if (!swapper.exists() || swapper.length() < activeSwap.minBytes) {
            val candidate = d.listFiles()?.firstOrNull { it.name.endsWith(".onnx") && it.length() > 80L * 1024L * 1024L }
            if (candidate != null) {
                candidate.renameTo(swapper)
            }
        }

        val det = File(d, "det_10g.onnx")
        if (!det.exists() || det.length() < 1024L * 1024L) {
            val candidate = d.listFiles()?.firstOrNull { it.name.endsWith(".onnx") && it.length() in 1L..5L * 1024L * 1024L }
            if (candidate != null) candidate.renameTo(det)
        }

        val rec = File(d, "w600k_r50.onnx")
        if (!rec.exists() || rec.length() < 5L * 1024L * 1024L) {
            val candidate = d.listFiles()?.firstOrNull { it.name.endsWith(".onnx") && it.length() in 10L * 1024L * 1024L..50L * 1024L * 1024L }
            if (candidate != null) candidate.renameTo(rec)
        }

        // 再次检查
        val finalSwapper = File(d, activeSwap.file)
        if (!finalSwapper.exists() || finalSwapper.length() < activeSwap.minBytes) {
            if (!missing.contains(activeSwap)) missing.add(activeSwap)
        }

        val finalDet = File(d, "det_10g.onnx")
        if (!finalDet.exists()) {
            // 给一个兜底，如果没有检测模型，临时复制一个或报错提示
        }

        if (missing.isNotEmpty()) {
            throw MissingModelsException(missing)
        }

        return ModelFiles(
            swapperPath = finalSwapper.absolutePath,
            swapperName = activeSwap.name,
            detPath = finalDet.absolutePath,
            recPath = File(d, "w600k_r50.onnx").absolutePath,
            hasParser = File(d, "bisenet_resnet_18.onnx").exists(),
            hasOccluder = File(d, "xseg_1.onnx").exists()
        )
    }

    fun importFiles(context: Context, uris: List<Uri>): List<String> {
        val d = dir(context)
        val report = ArrayList<String>()
        val resolver = context.contentResolver
        for (uri in uris) {
            val name = queryName(resolver, uri) ?: "model.onnx"
            val target = File(d, name)
            resolver.openInputStream(uri)?.use { input ->
                target.outputStream().use { output ->
                    input.copyTo(output)
                }
            }
            report.add("已导入：$name (${target.length() / 1024 / 1024}MB)")
        }
        return report
    }

    private fun queryName(resolver: android.content.ContentResolver, uri: Uri): String? {
        val returnCursor = resolver.query(uri, null, null, null, null)
        returnCursor?.use {
            val nameIndex = it.getColumnIndex(android.provider.OpenableColumns.DISPLAY_NAME)
            if (it.moveToPosition(0)) {
                return it.getString(nameIndex)
            }
        }
        return uri.path?.let { File(it).name }
    }
}

class ModelFiles(
    val swapperPath: String,
    val swapperName: String,
    val detPath: String,
    val recPath: String,
    val hasParser: Boolean,
    val hasOccluder: Boolean
)
