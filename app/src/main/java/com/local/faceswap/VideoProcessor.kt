package com.local.faceswap

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import java.io.File

object VideoProcessor {
    fun processVideo(
        context: Context,
        videoUri: Uri,
        engine: SwapEngine,
        feature: FloatArray,
        onProgress: (Int, Bitmap?) -> Unit
    ): Uri? {
        val retriever = MediaMetadataRetriever()
        retriever.setDataSource(context, videoUri)
        
        val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 1000L
        var width = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toInt() ?: 1280
        var height = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toInt() ?: 720

        // 保证宽高是偶数，否则编码器会崩溃
        if (width % 2 != 0) width--
        if (height % 2 != 0) height--

        val outputFile = File(context.cacheDir, "out_${System.currentTimeMillis()}.mp4")
        
        // 1. 配置视频编码器
        val format = MediaFormat.createVideoFormat("video/avc", width, height)
        format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
        format.setInteger(MediaFormat.KEY_BIT_RATE, 4_000_000)
        format.setInteger(MediaFormat.KEY_FRAME_RATE, 15) // 以 15 帧/秒处理
        format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        
        val codec = MediaCodec.createEncoderByType("video/avc")
        codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        val inputSurface = codec.createInputSurface()
        codec.start()
        
        val muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        var trackIndex = -1
        var isMuxerStarted = false
        val bufferInfo = MediaCodec.BufferInfo()
        
        val fps = 15
        val totalFrames = ((durationMs / 1000f) * fps).toInt().coerceAtLeast(1)
        
        for (i in 0 until totalFrames) {
            val timeUs = i * 1_000_000L / fps
            
            // 提取原视频该时间的画面
            val frame = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST)
            if (frame != null) {
                // 2. 执行换脸
                val swappedBmp = engine.swapFrame(frame, feature)
                
                // 3. 将换脸后的画面绘制到编码器的 Surface 上
                val surfaceCanvas = inputSurface.lockCanvas(null)
                // 缩放到视频的真实宽高
                surfaceCanvas.drawBitmap(swappedBmp, null, android.graphics.Rect(0, 0, width, height), null)
                inputSurface.unlockCanvasAndPost(surfaceCanvas)
                inputSurface.setPresentationTime(timeUs * 1000)
                
                // 通知 UI 进度和当前画面
                val progress = (i * 100 / totalFrames)
                onProgress(progress, swappedBmp)
            }
            
            // 4. 从编码器取出数据写入文件
            while (true) {
                val outIndex = codec.dequeueOutputBuffer(bufferInfo, 0)
                if (outIndex == MediaCodec.INFO_TRY_AGAIN_LATER) {
                    break
                } else if (outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    if (!isMuxerStarted) {
                        trackIndex = muxer.addTrack(codec.outputFormat)
                        muxer.start()
                        isMuxerStarted = true
                    }
                } else if (outIndex >= 0) {
                    val outputBuffer = codec.getOutputBuffer(outIndex)
                    if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) {
                        bufferInfo.size = 0
                    }
                    if (bufferInfo.size != 0 && isMuxerStarted && outputBuffer != null) {
                        outputBuffer.position(bufferInfo.offset)
                        outputBuffer.limit(bufferInfo.offset + bufferInfo.size)
                        muxer.writeSampleData(trackIndex, outputBuffer, bufferInfo)
                    }
                    codec.releaseOutputBuffer(outIndex, false)
                }
            }
        }
        
        // 5. 收尾清理
        codec.signalEndOfInputStream()
        var isDone = false
        while (!isDone) {
            val outIndex = codec.dequeueOutputBuffer(bufferInfo, 10000)
            if (outIndex == MediaCodec.INFO_TRY_AGAIN_LATER) {
                // 等待
            } else if (outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                if (!isMuxerStarted) {
                    trackIndex = muxer.addTrack(codec.outputFormat)
                    muxer.start()
                    isMuxerStarted = true
                }
            } else if (outIndex >= 0) {
                val outputBuffer = codec.getOutputBuffer(outIndex)
                if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) {
                    bufferInfo.size = 0
                }
                if (bufferInfo.size != 0 && isMuxerStarted && outputBuffer != null) {
                    outputBuffer.position(bufferInfo.offset)
                    outputBuffer.limit(bufferInfo.offset + bufferInfo.size)
                    muxer.writeSampleData(trackIndex, outputBuffer, bufferInfo)
                }
                codec.releaseOutputBuffer(outIndex, false)
                if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                    isDone = true
                }
            }
        }
        
        codec.stop()
        codec.release()
        muxer.stop()
        muxer.release()
        retriever.release()
        
        // 6. 保存到相册
        return saveVideoToGallery(context, outputFile)
    }

    private fun saveVideoToGallery(context: Context, file: File): Uri? {
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, "FaceSwap_${System.currentTimeMillis()}.mp4")
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/FaceSwap")
            }
        }
        val uri = context.contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: return null
        context.contentResolver.openOutputStream(uri)?.use { out ->
            file.inputStream().use { it.copyTo(out) }
        }
        return uri
    }
}
