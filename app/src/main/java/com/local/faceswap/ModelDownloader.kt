package com.local.faceswap

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

/**
 * 应用内下载模型：先走 hf-mirror.com 镜像，不行再走 huggingface.co；
 * 断点续传（.part 文件保留，下次继续），支持停止。
 */
object ModelDownloader {
    private val HOSTS = listOf("hf-mirror.com", "huggingface.co")

    fun downloadMissing(context: Context, swap: SwapModelSpec, cancel: CancelToken, onProgress: (String) -> Unit) {
        val dir = ModelStore.dir(context)
        val todo = ModelStore.missing(context, swap)
        if (todo.isEmpty()) {
            onProgress("模型已经齐全，不用下载。")
            return
        }
        var failed = 0
        val problems = ArrayList<String>()
        for ((idx, spec) in todo.withIndex()) {
            val prefix = "下载模型 ${idx + 1}/${todo.size}：${spec.name}（${spec.label}）"
            val ok = downloadOne(dir, spec, cancel) { msg -> onProgress("$prefix\n$msg") }
            if (cancel.cancelled) throw IllegalStateException("已停止。已下载的部分会保留，下次点“下载模型”继续。")
            if (ok != null) {
                failed++
                problems.add("${spec.name}：$ok")
            }
        }
        if (failed > 0) {
            throw IllegalStateException("有 $failed 个模型没下载成功：\n" + problems.joinToString("\n") +
                "\n可以再点一次“下载模型”继续（会从断点接着下），或换个网络后再试。")
        }
    }

    /** 成功返回 null，失败返回原因。 */
    private fun downloadOne(dir: File, spec: ModelStore.Spec, cancel: CancelToken, onProgress: (String) -> Unit): String? {
        val target = File(dir, spec.name)
        val part = File(dir, spec.name + ".part")
        var lastError = "未知错误"
        // 每个镜像最多试 2 轮，轮流换源
        for (round in 0 until 2) {
            for (host in HOSTS) {
                if (cancel.cancelled) return "已停止"
                val url = "https://$host/${spec.repo}/resolve/main/${spec.remote}"
                try {
                    fetch(url, part, spec.minBytes, host, cancel, onProgress)
                    if (cancel.cancelled) return "已停止"
                    if (part.length() < spec.minBytes) {
                        part.delete()
                        lastError = "$host 返回的文件不完整"
                        continue
                    }
                    if (target.exists()) target.delete()
                    if (!part.renameTo(target)) return "文件写入失败"
                    return null
                } catch (e: Throwable) {
                    lastError = "$host：${e.javaClass.simpleName} ${e.message ?: ""}".trim()
                }
            }
        }
        return lastError
    }

    private fun fetch(
        url: String, part: File, minBytes: Long, host: String,
        cancel: CancelToken, onProgress: (String) -> Unit
    ) {
        var existing = if (part.exists()) part.length() else 0L
        val conn = URL(url).openConnection() as HttpURLConnection
        try {
            conn.connectTimeout = 15_000
            conn.readTimeout = 25_000
            conn.instanceFollowRedirects = true
            conn.setRequestProperty("User-Agent", "LocalFaceSwap/2.0")
            if (existing > 0) conn.setRequestProperty("Range", "bytes=$existing-")
            val code = conn.responseCode
            val append: Boolean
            val total: Long
            when (code) {
                200 -> {
                    // 服务器不支持续传（或从头开始）：重新写
                    append = false
                    existing = 0L
                    total = conn.contentLengthLong
                }
                206 -> {
                    append = true
                    total = existing + conn.contentLengthLong
                }
                416 -> {
                    // 已经下完或断点不对
                    if (existing >= minBytes) return
                    part.delete()
                    throw IllegalStateException("断点无效，已清理，重试")
                }
                else -> throw IllegalStateException("HTTP $code")
            }
            if (total in 1 until minBytes) throw IllegalStateException("文件大小异常（${total / 1_000_000}MB）")

            var done = existing
            val startBytes = existing
            val startTime = System.nanoTime()
            var lastReport = 0L
            val buf = ByteArray(256 * 1024)
            conn.inputStream.use { input ->
                FileOutputStream(part, append).use { out ->
                    while (true) {
                        if (cancel.cancelled) return
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        done += n
                        val now = System.nanoTime()
                        if (now - lastReport > 500_000_000L) {
                            lastReport = now
                            val secs = (now - startTime) / 1e9
                            val speed = if (secs > 0.5) (done - startBytes) / 1e6 / secs else 0.0
                            val totalTxt = if (total > 0) "${total / 1_000_000}" else "?"
                            val eta = if (total > 0 && speed > 0.05) {
                                val s = ((total - done) / 1e6 / speed).toInt()
                                "，约剩 ${s / 60} 分 ${s % 60} 秒"
                            } else ""
                            onProgress("${done / 1_000_000} / $totalTxt MB，${"%.1f".format(speed)} MB/s$eta\n来源：$host")
                        }
                    }
                }
            }
            if (total > 0 && done < total) throw IllegalStateException("连接中断（${done / 1_000_000}/${total / 1_000_000}MB）")
        } finally {
            conn.disconnect()
        }
    }
}
