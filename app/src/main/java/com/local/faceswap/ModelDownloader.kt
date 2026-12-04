package com.local.faceswap

import android.content.Context
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

object ModelDownloader {
    // 文件大小阈值，防止下到一半断开导致模型损坏闪退
    data class ModelInfo(val name: String, val url: String, val minSize: Long)

    val MODELS = listOf(
        ModelInfo("det_10g.onnx", "https://huggingface.co/CountFloyd/deepfake/resolve/main/det_10g.onnx", 15L * 1024 * 1024),
        ModelInfo("w600k_r50.onnx", "https://huggingface.co/CountFloyd/deepfake/resolve/main/w600k_r50.onnx", 160L * 1024 * 1024),
        ModelInfo("inswapper_128_fp16.onnx", "https://huggingface.co/CountFloyd/deepfake/resolve/main/inswapper_128_fp16.onnx", 520L * 1024 * 1024)
    )

    fun isDownloaded(context: Context): Boolean {
        val dir = File(context.filesDir, "models")
        return MODELS.all { File(dir, it.name).exists() && File(dir, it.name).length() >= it.minSize }
    }

    fun download(context: Context, onProgress: (String) -> Unit) {
        val dir = File(context.filesDir, "models")
        if (!dir.exists()) dir.mkdirs()

        for (info in MODELS) {
            val file = File(dir, info.name)
            if (file.exists() && file.length() >= info.minSize) continue
            
            // 如果文件存在但太小，说明下坏了，删掉重下
            if (file.exists()) file.delete()

            onProgress("正在下载 ${info.name} ... (如果不小心断了，下次点下载会重新下载此文件)")
            val conn = URL(info.url).openConnection() as HttpURLConnection
            conn.connectTimeout = 15000
            conn.readTimeout = 15000
            conn.instanceFollowRedirects = true
            
            try {
                conn.inputStream.use { input ->
                    file.outputStream().use { output ->
                        input.copyTo(output, 1 shl 20)
                    }
                }
            } catch (e: Exception) {
                file.delete() // 断了就直接删，免得成毒药
                throw Exception("下载 ${info.name} 失败，请重试")
            }
            
            // 下载完再次校验
            if (file.length() < info.minSize) {
                file.delete()
                throw Exception("${info.name} 文件不完整，可能网络中断，请重试")
            }
        }
        onProgress("模型全部下载完成！")
    }
}
