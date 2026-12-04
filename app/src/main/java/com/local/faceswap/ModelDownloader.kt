package com.local.faceswap

import android.content.Context
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

object ModelDownloader {
    // 模型信息，注意 URL 已经换成国内镜像站 hf-mirror.com
    data class ModelInfo(val name: String, val url: String, val minSize: Long)

    val MODELS = listOf(
        ModelInfo("det_10g.onnx", "https://hf-mirror.com/CountFloyd/deepfake/resolve/main/det_10g.onnx", 15L * 1024 * 1024),
        ModelInfo("w600k_r50.onnx", "https://hf-mirror.com/CountFloyd/deepfake/resolve/main/w600k_r50.onnx", 160L * 1024 * 1024),
        ModelInfo("inswapper_128_fp16.onnx", "https://hf-mirror.com/CountFloyd/deepfake/resolve/main/inswapper_128_fp16.onnx", 520L * 1024 * 1024)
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
            // 已经下好了就跳过
            if (file.exists() && file.length() >= info.minSize) continue

            // 断点续传：看看本地有没有下了一半的
            val existingLength = if (file.exists()) file.length() else 0L
            
            val conn = URL(info.url).openConnection() as HttpURLConnection
            conn.connectTimeout = 15000
            conn.readTimeout = 30000 // 读超时加长一点，防止下载大文件时网络波动被切断
            conn.instanceFollowRedirects = true
            // 伪装成浏览器，防止被镜像站拦截
            conn.setRequestProperty("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
            
            // 如果有下载了一半的，告诉服务器我们要从那里继续下
            if (existingLength > 0) {
                conn.setRequestProperty("Range", "bytes=$existingLength-")
            }

            try {
                val responseCode = conn.responseCode
                // 206 = 断点续传成功，200 = 服务器不支持断点，重新开始下
                val isResume = responseCode == HttpURLConnection.HTTP_PARTIAL
                if (responseCode != HttpURLConnection.HTTP_OK && !isResume) {
                    throw Exception("服务器返回错误代码 $responseCode")
                }

                val totalSize = if (isResume) existingLength + conn.contentLengthLong else conn.contentLengthLong
                
                conn.inputStream.use { input ->
                    file.outputStream().use { output ->
                        if (!isResume && existingLength > 0) {
                            // 如果服务器不支持续传，只能把原来残缺的文件清空重头下
                            file.delete()
                        }
                        // 如果是续传，就用 append = true
                        val out = if (isResume) file.outputStream().append() else output
                        val buffer = ByteArray(1 shl 20) // 1MB 缓冲
                        var bytesRead: Int
                        var totalRead = existingLength
                        var lastUpdate = 0L

                        while (input.read(buffer).also { bytesRead = it } != -1) {
                            out.write(buffer, 0, bytesRead)
                            totalRead += bytesRead
                            
                            // 每500毫秒更新一次界面，防止卡顿
                            val now = System.currentTimeMillis()
                            if (now - lastUpdate > 500) {
                                val progress = if (totalSize > 0) (totalRead * 100 / totalSize) else 0
                                val currentMb = totalRead / 1024 / 1024
                                val totalMb = totalSize / 1024 / 1024
                                onProgress("正在下载 ${info.name}\n进度：$progress% ($currentMb / $totalMb MB)")
                                lastUpdate = now
                            }
                        }
                        out.flush()
                        out.close()
                    }
                }
            } catch (e: Exception) {
                throw Exception("下载 ${info.name} 失败，网络可能中断。\n请重新点击下载按钮，会断点续传！")
            } finally {
                conn.disconnect()
            }
            
            if (file.length() < info.minSize) {
                throw Exception("${info.name} 文件校验不完整，请重新点下载续传")
            }
        }
        onProgress("🎉 模型全部下载完成！")
    }
}
