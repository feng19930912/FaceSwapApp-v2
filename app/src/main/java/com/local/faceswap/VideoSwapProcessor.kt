package com.local.faceswap

import android.graphics.Bitmap

class VideoSwapProcessor(
    private val engine: FaceSwapEngine
) {
    // 视频处理中的轻量人脸跟踪缓存
    private var lastFaces: List<DetectedFace>? = null
    private var frameCounter = 0

    /**
     * 处理单帧视频流换脸
     */
    fun swapVideoFrame(
        frameBitmap: Bitmap,
        identity: SourceIdentity,
        forceAllFaces: Boolean = false
    ): Bitmap {
        // 直接复用引擎的图片换脸与平滑逻辑
        val result = engine.swap(frameBitmap, identity, forceAllFaces)
        frameCounter++
        return result.bitmap
    }

    /**
     * 重置视频处理状态（在切换视频或重新播放时调用）
     */
    fun reset() {
        lastFaces = null
        frameCounter = 0
    }
}
