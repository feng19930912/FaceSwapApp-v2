package com.local.faceswap

import android.content.Context
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.os.SystemClock
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min

class CancelToken {
    @Volatile
    var cancelled = false
}

class VideoProgress(val percent: Int, val frames: Int, val etaSeconds: Long)

object VideoSwapProcessor {
    private const val TIMEOUT_US = 10_000L
    private const val MAX_LONG_SIDE = 360
    private val conversionPool = Executors.newFixedThreadPool(4)

    private class YuvParams(val full: Boolean, val bt709: Boolean)

    /** 视频里扫出来的一个人：缩略图 + 身份向量 + 出现次数。 */
    class PersonCandidate(val thumb: android.graphics.Bitmap, val embedding: FloatArray, val appearances: Int)

    /** 在视频里均匀抽几帧，找出里面有几个不同的人（按身份向量聚类），给用户挑“要换的是谁”。 */
    fun scanPeople(context: Context, uri: Uri, engine: FaceSwapEngine, samples: Int = 8): List<PersonCandidate> {
        class Cluster(var sum: FloatArray, var count: Int, var thumb: android.graphics.Bitmap, var area: Float)
        val clusters = ArrayList<Cluster>()
        val r = android.media.MediaMetadataRetriever()
        try {
            r.setDataSource(context, uri)
            val durMs = r.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            for (s in 0 until samples) {
                val tUs = if (durMs <= 0L) 0L else durMs * 1000L * (2 * s + 1) / (2 * samples)
                val raw = r.getFrameAtTime(tUs, android.media.MediaMetadataRetriever.OPTION_CLOSEST) ?: continue
                val k = min(1f, 960f / max(raw.width, raw.height))
                val bmp = if (k < 1f) android.graphics.Bitmap.createScaledBitmap(
                    raw, (raw.width * k).toInt().coerceAtLeast(2), (raw.height * k).toInt().coerceAtLeast(2), true
                ) else raw
                for (c in engine.findFaces(bmp)) {
                    var hit: Cluster? = null
                    var hitSim = 0.40f
                    for (cl in clusters) {
                        var n = 0f
                        for (v in cl.sum) n += v * v
                        n = kotlin.math.sqrt(n)
                        if (n < 1e-6f) continue
                        var d = 0f
                        for (i in c.embedding.indices) d += c.embedding[i] * cl.sum[i] / n
                        if (d > hitSim) { hitSim = d; hit = cl }
                    }
                    val f = c.face
                    val area = (f.x2 - f.x1) * (f.y2 - f.y1)
                    val target = hit ?: Cluster(FloatArray(c.embedding.size), 0, bmp, 0f).also { clusters.add(it) }
                    for (i in c.embedding.indices) target.sum[i] += c.embedding[i]
                    target.count++
                    if (area > target.area || target.count == 1) {
                        val mx = (f.x2 - f.x1) * 0.4f
                        val my = (f.y2 - f.y1) * 0.4f
                        val x1 = (f.x1 - mx).toInt().coerceIn(0, bmp.width - 2)
                        val y1 = (f.y1 - my).toInt().coerceIn(0, bmp.height - 2)
                        val x2 = (f.x2 + mx).toInt().coerceIn(x1 + 1, bmp.width)
                        val y2 = (f.y2 + my).toInt().coerceIn(y1 + 1, bmp.height)
                        val crop = android.graphics.Bitmap.createBitmap(bmp, x1, y1, x2 - x1, y2 - y1)
                        val th = 200f / max(crop.width, crop.height)
                        target.thumb = android.graphics.Bitmap.createScaledBitmap(
                            crop, (crop.width * th).toInt().coerceAtLeast(1), (crop.height * th).toInt().coerceAtLeast(1), true
                        )
                        target.area = area
                    }
                }
            }
        } finally {
            runCatching { r.release() }
        }
        return clusters.sortedWith(compareByDescending<Cluster> { it.count }.thenByDescending { it.area }).take(6).map { cl ->
            var n = 0f
            for (v in cl.sum) n += v * v
            n = kotlin.math.sqrt(n)
            val e = FloatArray(cl.sum.size) { i -> if (n > 1e-6f) cl.sum[i] / n else 0f }
            PersonCandidate(cl.thumb, e, cl.count)
        }
    }

    fun process(
        context: Context,
        videoUri: Uri,
        engine: FaceSwapEngine,
        source: SourceIdentity,
        allFaces: Boolean,
        fpsCap: Int,
        cancel: CancelToken,
        lock: FloatArray? = null,
        onProgress: (VideoProgress) -> Unit
    ): File {
        val extractor = MediaExtractor()
        var audioExtractor: MediaExtractor? = null
        var decoder: MediaCodec? = null
        var encoder: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var muxerStarted = false
        var success = false
        val outFile = File(context.cacheDir, "swapped_${System.currentTimeMillis()}.mp4")

        try {
            extractor.setDataSource(context, videoUri, null)
            var vTrack = -1
            var aTrack = -1
            for (i in 0 until extractor.trackCount) {
                val mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME) ?: continue
                if (vTrack < 0 && mime.startsWith("video/")) vTrack = i
                else if (aTrack < 0 && mime.startsWith("audio/")) aTrack = i
            }
            if (vTrack < 0) throw IllegalStateException("这个文件里没有视频画面")

            extractor.selectTrack(vTrack)
            val vFormat = extractor.getTrackFormat(vTrack)
            val mime = vFormat.getString(MediaFormat.KEY_MIME)!!
            val srcW = vFormat.getInteger(MediaFormat.KEY_WIDTH)
            val srcH = vFormat.getInteger(MediaFormat.KEY_HEIGHT)
            val rotation = if (vFormat.containsKey(MediaFormat.KEY_ROTATION)) {
                vFormat.getInteger(MediaFormat.KEY_ROTATION)
            } else 0
            val durationUs = if (vFormat.containsKey(MediaFormat.KEY_DURATION)) {
                vFormat.getLong(MediaFormat.KEY_DURATION)
            } else 0L
            val srcFps = readFps(vFormat)
            val outFps = if (fpsCap > 0) min(fpsCap, srcFps) else srcFps
            val stepUs = 1_000_000L / max(1, outFps)

            val upW = if (rotation == 90 || rotation == 270) srcH else srcW
            val upH = if (rotation == 90 || rotation == 270) srcW else srcH
            val scale = min(1f, MAX_LONG_SIDE.toFloat() / max(upW, upH))
            val outW = max(2, ((upW * scale).toInt() / 2) * 2)
            val outH = max(2, ((upH * scale).toInt() / 2) * 2)

            vFormat.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            val dec = MediaCodec.createDecoderByType(mime)
            decoder = dec
            dec.configure(vFormat, null, null, 0)
            dec.start()
            var decParams = paramsOf(vFormat, srcH)

            val encBt709 = outH >= 720
            val bitrate = (outW.toLong() * outH * outFps * 0.15).toInt().coerceIn(2_000_000, 25_000_000)
            val encFormat = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, outW, outH).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
                setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
                setInteger(MediaFormat.KEY_FRAME_RATE, outFps)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
                setInteger(
                    MediaFormat.KEY_COLOR_STANDARD,
                    if (encBt709) MediaFormat.COLOR_STANDARD_BT709 else MediaFormat.COLOR_STANDARD_BT601_NTSC
                )
                setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_LIMITED)
            }
            val enc = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            encoder = enc
            enc.configure(encFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            enc.start()

            val mux = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            muxer = mux

            if (aTrack >= 0) {
                val ae = MediaExtractor()
                ae.setDataSource(context, videoUri, null)
                ae.selectTrack(aTrack)
                audioExtractor = ae
            }

            var videoTrackIdx = -1
            var audioTrackIdx = -1
            val encInfo = MediaCodec.BufferInfo()

            fun drainEncoder(timeoutUs: Long): Boolean {
                while (true) {
                    val idx = enc.dequeueOutputBuffer(encInfo, timeoutUs)
                    if (idx == MediaCodec.INFO_TRY_AGAIN_LATER) return false
                    if (idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                        videoTrackIdx = mux.addTrack(enc.outputFormat)
                        val ae = audioExtractor
                        if (ae != null) {
                            audioTrackIdx = try {
                                mux.addTrack(ae.getTrackFormat(aTrack))
                            } catch (_: Exception) {
                                -1
                            }
                        }
                        mux.start()
                        muxerStarted = true
                    } else if (idx >= 0) {
                        val buf = enc.getOutputBuffer(idx)
                        if (encInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) encInfo.size = 0
                        if (buf != null && encInfo.size > 0 && muxerStarted) {
                            buf.position(encInfo.offset)
                            buf.limit(encInfo.offset + encInfo.size)
                            mux.writeSampleData(videoTrackIdx, buf, encInfo)
                        }
                        enc.releaseOutputBuffer(idx, false)
                        if (encInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return true
                    }
                }
            }

            fun encodeFrame(px: IntArray, ptsUs: Long) {
                var inIdx = -1
                while (inIdx < 0) {
                    if (cancel.cancelled) throw IllegalStateException("已取消")
                    inIdx = enc.dequeueInputBuffer(TIMEOUT_US)
                    drainEncoder(0)
                }
                val image = enc.getInputImage(inIdx) ?: throw IllegalStateException("编码器不支持 YUV 输入")
                fillEncoderInput(image, px, outW, outH, encBt709)
                enc.queueInputBuffer(inIdx, 0, outW * outH * 3 / 2, ptsUs, 0)
            }

            val tracker = VideoTracker().also { it.lock = lock }
            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            var nextKeepUs = Long.MIN_VALUE
            var lastPts = 0L
            var processed = 0
            val t0 = SystemClock.elapsedRealtime()

            while (!outputDone) {
                if (cancel.cancelled) throw IllegalStateException("已取消")

                if (!inputDone) {
                    val inIdx = dec.dequeueInputBuffer(TIMEOUT_US)
                    if (inIdx >= 0) {
                        val input = dec.getInputBuffer(inIdx)!!
                        val n = extractor.readSampleData(input, 0)
                        if (n < 0) {
                            dec.queueInputBuffer(inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            dec.queueInputBuffer(inIdx, 0, n, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIdx = dec.dequeueOutputBuffer(info, TIMEOUT_US)
                if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    decParams = paramsOf(dec.outputFormat, srcH)
                } else if (outIdx >= 0) {
                    val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    val pts = info.presentationTimeUs
                    if (info.size > 0) {
                        if (nextKeepUs == Long.MIN_VALUE) nextKeepUs = pts
                        if (pts + stepUs / 4 >= nextKeepUs) {
                            nextKeepUs += stepUs
                            if (nextKeepUs < pts) nextKeepUs = pts + stepUs

                            val image = dec.getOutputImage(outIdx)
                            if (image != null) {
                                val frame = try {
                                    imageToFrame(image, rotation, srcW, srcH, outW, outH, decParams)
                                } finally {
                                    image.close()
                                }
                                val swapped = engine.swapVideoFrame(frame, source, allFaces, tracker)
                                encodeFrame(swapped, pts)
                                lastPts = pts
                                processed++

                                val ratio = if (durationUs > 0) {
                                    (pts.toDouble() / durationUs).coerceIn(0.0, 1.0)
                                } else 0.0
                                val elapsed = (SystemClock.elapsedRealtime() - t0) / 1000.0
                                val eta = if (ratio > 0.01) {
                                    (elapsed * (1 - ratio) / ratio).toLong()
                                } else -1L
                                onProgress(VideoProgress((ratio * 100).toInt(), processed, eta))
                            }
                        }
                    }
                    dec.releaseOutputBuffer(outIdx, false)
                    if (eos) outputDone = true
                }
            }

            if (processed == 0) throw IllegalStateException("没有读到可处理的视频画面")

            var inIdx = -1
            while (inIdx < 0) {
                inIdx = enc.dequeueInputBuffer(TIMEOUT_US)
                drainEncoder(0)
            }
            enc.queueInputBuffer(inIdx, 0, 0, lastPts, MediaCodec.BUFFER_FLAG_END_OF_STREAM)

            var encDone = false
            while (!encDone) {
                if (cancel.cancelled) throw IllegalStateException("已取消")
                encDone = drainEncoder(TIMEOUT_US)
            }

            val ae = audioExtractor
            if (muxerStarted && ae != null && audioTrackIdx >= 0) {
                val buf = ByteBuffer.allocate(1 shl 20)
                val ainfo = MediaCodec.BufferInfo()
                while (true) {
                    val size = ae.readSampleData(buf, 0)
                    if (size < 0) break
                    val flags = if (ae.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0) {
                        MediaCodec.BUFFER_FLAG_KEY_FRAME
                    } else 0
                    ainfo.set(0, size, ae.sampleTime, flags)
                    mux.writeSampleData(audioTrackIdx, buf, ainfo)
                    ae.advance()
                }
            }

            if (!muxerStarted) throw IllegalStateException("编码器没有输出任何数据")
            mux.stop()
            muxerStarted = false
            success = true
            return outFile
        } finally {
            runCatching { decoder?.stop() }
            runCatching { decoder?.release() }
            runCatching { encoder?.stop() }
            runCatching { encoder?.release() }
            runCatching { if (muxerStarted) muxer?.stop() }
            runCatching { muxer?.release() }
            runCatching { extractor.release() }
            runCatching { audioExtractor?.release() }
            if (!success) outFile.delete()
        }
    }

    private fun readFps(f: MediaFormat): Int {
        if (!f.containsKey(MediaFormat.KEY_FRAME_RATE)) return 30
        val value = try {
            f.getInteger(MediaFormat.KEY_FRAME_RATE)
        } catch (_: Exception) {
            try {
                f.getFloat(MediaFormat.KEY_FRAME_RATE).toInt()
            } catch (_: Exception) {
                30
            }
        }
        return value.coerceIn(1, 60)
    }

    private fun paramsOf(f: MediaFormat, height: Int): YuvParams {
        val std = if (f.containsKey(MediaFormat.KEY_COLOR_STANDARD)) {
            f.getInteger(MediaFormat.KEY_COLOR_STANDARD)
        } else -1
        val bt709 = when (std) {
            MediaFormat.COLOR_STANDARD_BT709,
            MediaFormat.COLOR_STANDARD_BT2020 -> true
            MediaFormat.COLOR_STANDARD_BT601_PAL,
            MediaFormat.COLOR_STANDARD_BT601_NTSC -> false
            else -> height >= 720
        }
        val range = if (f.containsKey(MediaFormat.KEY_COLOR_RANGE)) {
            f.getInteger(MediaFormat.KEY_COLOR_RANGE)
        } else -1
        return YuvParams(range == MediaFormat.COLOR_RANGE_FULL, bt709)
    }

    private fun imageToFrame(
        image: Image,
        rotation: Int,
        srcW: Int,
        srcH: Int,
        outW: Int,
        outH: Int,
        p: YuvParams
    ): Frame {
        if (image.format != android.graphics.ImageFormat.YUV_420_888) {
            throw IllegalStateException("暂不支持这种视频格式（10-bit/HDR 视频，像素格式 ${image.format}）")
        }

        val crop = image.cropRect
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val yRow = yPlane.rowStride
        val uRow = uPlane.rowStride
        val uPix = uPlane.pixelStride
        val vRow = vPlane.rowStride
        val vPix = vPlane.pixelStride

        val upW = if (rotation == 90 || rotation == 270) srcH else srcW
        val upH = if (rotation == 90 || rotation == 270) srcW else srcH

        val yScale = if (p.full) 1f else 1.164383f
        val yOff = if (p.full) 0 else 16

        val rv: Float
        val gu: Float
        val gv: Float
        val bu: Float
        if (p.bt709) {
            if (p.full) {
                rv = 1.5748f; gu = 0.1873f; gv = 0.4681f; bu = 1.8556f
            } else {
                rv = 1.792741f; gu = 0.213249f; gv = 0.532909f; bu = 2.112402f
            }
        } else {
            if (p.full) {
                rv = 1.402f; gu = 0.344136f; gv = 0.714136f; bu = 1.772f
            } else {
                rv = 1.596027f; gu = 0.391762f; gv = 0.812968f; bu = 2.017232f
            }
        }

        val px = IntArray(outW * outH)
        val futures = (0 until 4).map { worker ->
            val y0 = (worker * outH) / 4
            val y1 = ((worker + 1) * outH) / 4
            conversionPool.submit {
                for (oy in y0 until y1) {
                    val uy = (oy.toLong() * upH / outH).toInt()
                    var offset = oy * outW
                    for (ox in 0 until outW) {
                        val ux = (ox.toLong() * upW / outW).toInt()
                        val sx: Int
                        val sy: Int
                        when (rotation) {
                            90 -> { sx = uy; sy = srcH - 1 - ux }
                            180 -> { sx = srcW - 1 - ux; sy = srcH - 1 - uy }
                            270 -> { sx = srcW - 1 - uy; sy = ux }
                            else -> { sx = ux; sy = uy }
                        }

                        val cx = sx + crop.left
                        val cy = sy + crop.top
                        val yv = yBuf.get(cy * yRow + cx).toInt() and 0xFF
                        val uvx = cx shr 1
                        val uvy = cy shr 1
                        val u = (uBuf.get(uvy * uRow + uvx * uPix).toInt() and 0xFF) - 128
                        val v = (vBuf.get(uvy * vRow + uvx * vPix).toInt() and 0xFF) - 128
                        val yy = (yv - yOff) * yScale

                        val r = (yy + rv * v).toInt().coerceIn(0, 255)
                        val g = (yy - gu * u - gv * v).toInt().coerceIn(0, 255)
                        val b = (yy + bu * u).toInt().coerceIn(0, 255)
                        px[offset++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    }
                }
            }
        }
        futures.forEach { it.get() }
        return Frame(outW, outH, px)
    }

    private fun fillEncoderInput(image: Image, px: IntArray, w: Int, h: Int, bt709: Boolean) {
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val yRow = yPlane.rowStride
        val uRow = uPlane.rowStride
        val uPix = uPlane.pixelStride
        val vRow = vPlane.rowStride
        val vPix = vPlane.pixelStride

        val ky: FloatArray
        val ku: FloatArray
        val kv: FloatArray
        if (bt709) {
            ky = floatArrayOf(0.1826f, 0.6142f, 0.0620f)
            ku = floatArrayOf(-0.1006f, -0.3386f, 0.4392f)
            kv = floatArrayOf(0.4392f, -0.3989f, -0.0403f)
        } else {
            ky = floatArrayOf(0.2568f, 0.5041f, 0.0979f)
            ku = floatArrayOf(-0.1482f, -0.2910f, 0.4392f)
            kv = floatArrayOf(0.4392f, -0.3678f, -0.0714f)
        }

        val futures = (0 until 4).map { worker ->
            val y0 = (worker * h) / 4
            val y1 = ((worker + 1) * h) / 4
            conversionPool.submit {
                for (y in y0 until y1) {
                    for (x in 0 until w) {
                        val pixel = px[y * w + x]
                        val r = (pixel shr 16) and 0xFF
                        val g = (pixel shr 8) and 0xFF
                        val b = pixel and 0xFF
                        val yv = 16f + ky[0] * r + ky[1] * g + ky[2] * b
                        yBuf.put(y * yRow + x, yv.toInt().coerceIn(16, 235).toByte())
                    }
                }
            }
        }
        futures.forEach { it.get() }

        val chromaWorkers = (0 until 4).map { worker ->
            val cy0 = (worker * (h / 2)) / 4
            val cy1 = ((worker + 1) * (h / 2)) / 4
            conversionPool.submit {
                for (cy in cy0 until cy1) {
                    for (cx in 0 until w / 2) {
                        var r = 0
                        var g = 0
                        var b = 0
                        for (dy in 0..1) {
                            for (dx in 0..1) {
                                val pixel = px[(cy * 2 + dy) * w + (cx * 2 + dx)]
                                r += (pixel shr 16) and 0xFF
                                g += (pixel shr 8) and 0xFF
                                b += pixel and 0xFF
                            }
                        }
                        val rf = r / 4f
                        val gf = g / 4f
                        val bf = b / 4f
                        val uv = 128f + ku[0] * rf + ku[1] * gf + ku[2] * bf
                        val vv = 128f + kv[0] * rf + kv[1] * gf + kv[2] * bf
                        uBuf.put(cy * uRow + cx * uPix, uv.toInt().coerceIn(16, 240).toByte())
                        vBuf.put(cy * vRow + cx * vPix, vv.toInt().coerceIn(16, 240).toByte())
                    }
                }
            }
        }
        chromaWorkers.forEach { it.get() }
    }
}
