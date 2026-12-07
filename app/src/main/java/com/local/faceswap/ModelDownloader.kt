package com.local.faceswap

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

object ModelDownloader {

    /**
     * 下载指定的模型文件，并带有实时进度回调
     */
    fun downloadModel(
        context: Context,
        spec: SwapModelSpec,
        onProgress: (Float) -> Unit,
        onError: (Exception) -> Unit
    ): File? {
        val dir = ModelStore.dir(context)
        val targetFile = File(dir, spec.file)

        // 如果本地文件已经存在且大小合规，直接跳过下载
        if (targetFile.exists() && targetFile.length() >= spec.minBytes) {
            onProgress(1f)
            return targetFile
        }

        val urlString = when (spec.id) {
            "inswapper_128" -> "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
            "simswap_224" -> "https://huggingface.co/netrunner-exe/SimSwap-models/resolve/main/simswap_224.onnx"
            else -> spec.repo.let { if (it.isNotEmpty()) "https://huggingface.co/$it/resolve/main/${spec.file}" else return null }
        }

        try {
            val url = URL(urlString)
            val connection = url.openConnection() as HttpURLConnection
            connection.instanceFollowRedirects = true
            connection.connect()

            val responseCode = connection.responseCode
            if (responseCode != HttpURLConnection.HTTP_OK) {
                throw RuntimeException("下载失败，服务器响应码: $responseCode")
            }

            val totalBytes = connection.contentLength.toLong()
            val inputStream = connection.inputStream
            val outputStream = FileOutputStream(targetFile)

            val buffer = ByteArray(8192)
            var bytesRead: Int
            var downloadedBytes = 0L

            inputStream.use { input ->
                outputStream.use { output ->
                    while (input.read(buffer).also { bytesRead = it } != -1) {
                        output.write(buffer, 0, bytesRead)
                        downloadedBytes += bytesRead
                        if (totalBytes > 0) {
                            val progress = downloadedBytes.toFloat() / totalBytes.toFloat()
                            onProgress(progress)
                        }
                    }
                }
            }
            return targetFile
        } catch (e: Exception) {
            e.printStackTrace()
            onError(e)
            if (targetFile.exists()) {
                targetFile.delete() // 清理未下载完的残留文件
            }
            return null
        }
    }
}
