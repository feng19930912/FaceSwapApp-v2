package com.local.faceswap

import android.graphics.Bitmap

class VideoSwapProcessor(
    private val engine: FaceSwapEngine
) {
    // 兼容之前调用的占位结构
    fun swapVideoFrame(frame: Bitmap, identity: SourceIdentity): Bitmap {
        val result = engine.swap(frame, identity, false)
        return result.bitmap
    }
}
