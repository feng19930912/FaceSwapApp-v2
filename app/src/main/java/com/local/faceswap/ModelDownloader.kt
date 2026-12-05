package com.local.faceswap

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

object ModelDownloader {
    // 每个模型配置多个备用链接，如果第一个失效，会自动尝试下一个
    data class ModelInfo(val name: String, val urls: List<String>, val minSize: Long)

    val MODELS = listOf(
        ModelInfo(
            "det_10g.onnx",
            listOf(
                "https://hf-mirror.com/public-data/insightface/resolve/main/models/buffalo_l/det_10g.onnx",
                "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/det_10g.onnx"
            ),
            15L * 1024 * 1024
        ),
        ModelInfo(
            "w600k_r50.onnx",
            listOf(
                "https://hf-mirror.com/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
                "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx"
            ),
            160L * 1024 * 1024
        ),
        ModelInfo(
            "inswapper_128_fp16.onnx",
            listOf(
                "https://cnb.cool/O.o-AI/O.o-models/-/lfs/c4eccca86ad177586c85c28bf1a64a9d9ed237e283a15818d831f7facfd3f420",
                "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
            ),
            520L * 1024 * 1024
        )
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

            var existingLength = 0L
            if (file.exists()) {
                existingLength = file.length()
            }

            var lastError: Exception? = null
            var success = false

            // 依次尝试备用链接
            for (url in info.urls) {
                try {
                    val conn = URL(url).openConnection() as HttpURLConnection
                    conn.connectTimeout = 15000
                    conn.readTimeout = 30000
                    conn.instanceFollowRedirects = true
                    conn.setRequestProperty("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

                    if (existingLength > 0) {
                        conn.setRequestProperty("Range", "bytes=$existingLength-")
                    }

                    val responseCode = conn.responseCode
                    val isResume = (responseCode == HttpURLConnection.HTTP_PARTIAL)

                    // 如果当前链接失效(404等)，直接抛出异常，尝试下一个
                    if (responseCode != HttpURLConnection.HTTP_OK && !isResume) {
                        throw Exception("当前链接失效，返回码: $responseCode")
                    }

                    if (!isResume) {
                        existingLength = 0L
                    }

                    val contentLength = conn.contentLengthLong
                    val totalSize = if (contentLength > 0) existingLength + contentLength else -1L

                    conn.inputStream.use { input ->
                        FileOutputStream(file, isResume).use { out ->
                            val buffer = ByteArray(1 shl 20)
                            var bytesRead: Int
                            var totalRead = existingLength
                            var lastUpdate = 0L

                            while (input.read(buffer).also { bytesRead = it } != -1) {
                                out.write(buffer, 0, bytesRead)
                                totalRead += bytesRead

                                val now = System.currentTimeMillis()
                                if (now - lastUpdate > 500) {
                                    val currentMb = totalRead / (1024 * 1024)
                                    if (totalSize > 0) {
                                        val totalMb = totalSize / (1024 * 1024)
                                        val progress = ((totalRead.toDouble() / totalSize) * 100).toInt()
                                        onProgress("正在下载 ${info.name}\n进度：$progress% ($currentMb / $totalMb MB)")
                                    } else {
                                        onProgress("正在下载 ${info.name}\n已下载：$currentMb MB")
                                    }
                                    lastUpdate = now
                                }
                            }
                            out.flush()
                        }
                    }
                    conn.disconnect()

                    if (file.length() < info.minSize) {
                        throw Exception("文件校验不完整")
                    }

                    success = true
                    break // 下载成功，跳出重试循环，继续下载下一个模型

                } catch (e: Exception) {
                    lastError = e
                    // 下载失败时不清空已有文件，保留断点，尝试下一个备用链接
                }
            }

            if (!success) {
                throw Exception("下载 ${info.name} 失败：${lastError?.message ?: "所有链接均不可用"}\n请重新点击下载，会断点续传！")
            }
        }
        onProgress("🎉 模型全部下载完成！")
    }
}
