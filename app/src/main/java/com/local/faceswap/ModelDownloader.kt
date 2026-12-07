package com.local.faceswap

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.URL

object ModelDownloader {
    fun downloadModel(context: Context, spec: SwapModelSpec, onProgress: (Float) -> Unit): File {
        val dir = ModelStore.dir(context)
        val targetFile = File(dir, spec.file)
        
        // 如果本地文件已经足够大，直接返回
        if (targetFile.exists() && targetFile.length() >= spec.minBytes) {
            onProgress(1f)
            return targetFile
        }

        val urlString = when (spec.id) {
            "inswapper_128" -> "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
            else -> "https://huggingface.co/netrunner-exe/SimSwap-models/resolve/main/simswap_224.onnx"
        }

        val url = URL(urlString)
        val connection = url.openConnection()
        val totalBytes = connection.contentLength.toLong()
        
        connection.getInputStream().use { input ->
            FileOutputStream(targetFile).use { output ->
                val buffer = ByteArray(8192)
                var bytesRead: Int
                var downloadedBytes = 0L
                while (input.read(buffer).also { bytesRead = it } != -1) {
                    output.write(buffer, 0, bytesRead)
                    downloadedBytes += bytesRead
                    if (totalBytes > 0) {
                        onProgress(downloadedBytes.toFloat() / totalBytes)
                    }
                }
            }
        }
        return targetFile
    }
}
