package com.local.faceswap

import android.content.Context
import android.net.Uri
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.security.MessageDigest
import java.util.zip.Deflater
import java.util.zip.DeflaterOutputStream
import java.util.zip.Inflater
import java.util.zip.InflaterInputStream

/** 首次分析时生成、后续更换身份时复用的单帧目标数据。像素缓存只保存目标脸，不保存旧身份的生成结果。 */
data class PreparedFaceCache(
    val size: Int,
    val targetHwc: ByteArray,
    val affine: FloatArray,          // a,b,tx,ty：原图 -> 模型裁剪坐标
    val occlusionMask: ByteArray?,   // 256x256，0..255；null 表示没有可用遮挡模型
    val selfKps: FloatArray,
    val othersKps: List<FloatArray>,
    val gate: Float
)

data class VideoSourceFile(val file: File, val sha256: String, val cacheDirectory: File)
data class SwapFaceOutput(val swapped: FloatArray, val cache: PreparedFaceCache)

/** Per-track temporal state used while replaying cached frames for a new identity. */
class PreparedSwapTrackState {
    val previousCrops: MutableList<FloatArray?> = mutableListOf()
    val previousKps: MutableList<FloatArray?> = mutableListOf()
    val framesSinceSwap: MutableList<Int> = mutableListOf()
}

/** 缓存键包含所有会改变逐帧预处理结果的设置；身份照片不属于缓存键。 */
data class VideoCacheDescriptor(
    val sourceHash: String,
    val modelSignature: String,
    val sourceWidth: Int,
    val sourceHeight: Int,
    val rotation: Int,
    val outputWidth: Int,
    val outputHeight: Int,
    val outputFps: Int,
    val fpsCap: Int,
    val allFaces: Boolean
) {
    fun key(): String = listOf(
        CACHE_VERSION.toString(), sourceHash, modelSignature,
        sourceWidth.toString(), sourceHeight.toString(), rotation.toString(),
        outputWidth.toString(), outputHeight.toString(), outputFps.toString(),
        fpsCap.toString(), if (allFaces) "all" else "primary"
    ).joinToString("#")

    companion object { const val CACHE_VERSION = 1 }
}

class CacheMismatchException(message: String) : Exception(message)

/** 本地原视频 + 分析缓存。视频文件留在 filesDir，避免 GetContent 临时授权失效。 */
object VideoSwapCacheStore {
    private const val MAGIC = 0x46535743 // FSWC
    private const val END_MARKER = Long.MIN_VALUE
    private const val CACHE_FILE = "analysis_v1.bin"

    fun prepareSource(context: Context, uri: Uri): VideoSourceFile {
        val root = File(context.filesDir, "reswap_cache").apply { mkdirs() }
        val temp = File(root, "incoming_${System.currentTimeMillis()}.tmp")
        try {
            val input = context.contentResolver.openInputStream(uri)
                ?: throw IllegalStateException("无法读取所选视频")
            input.use { src -> temp.outputStream().buffered(1 shl 20).use { dst -> src.copyTo(dst, 1 shl 20) } }
            val hash = sha256(temp)
            val dir = File(root, hash).apply { mkdirs() }
            val source = File(dir, "source.mp4")
            if (source.isFile && source.length() == temp.length()) {
                temp.delete()
            } else {
                if (source.exists()) source.delete()
                if (!temp.renameTo(source)) {
                    temp.copyTo(source, overwrite = true)
                    temp.delete()
                }
            }
            return VideoSourceFile(source, hash, dir)
        } finally {
            if (temp.exists()) temp.delete()
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered(1 shl 20).use { input ->
            val buffer = ByteArray(1 shl 20)
            while (true) {
                val n = input.read(buffer)
                if (n < 0) break
                digest.update(buffer, 0, n)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xFF) }
    }

    fun openReader(directory: File, descriptor: VideoCacheDescriptor): Reader? {
        val file = File(directory, CACHE_FILE)
        if (!file.isFile || file.length() < 16L) return null
        return try {
            Reader(file, descriptor)
        } catch (_: Throwable) {
            null
        }
    }

    fun createWriter(directory: File, descriptor: VideoCacheDescriptor): Writer =
        Writer(directory, descriptor)

    fun invalidate(directory: File) {
        File(directory, CACHE_FILE).delete()
        File(directory, "$CACHE_FILE.tmp").delete()
    }

    class Writer(directory: File, descriptor: VideoCacheDescriptor) {
        private val finalFile = File(directory, CACHE_FILE)
        private val tempFile = File(directory, "$CACHE_FILE.tmp")
        private val out: DataOutputStream
        private var frameCount = 0
        private var finished = false

        init {
            directory.mkdirs()
            tempFile.delete()
            out = DataOutputStream(DeflaterOutputStream(BufferedOutputStream(FileOutputStream(tempFile), 1 shl 20), Deflater(Deflater.BEST_SPEED), 1 shl 20))
            out.writeInt(MAGIC)
            out.writeUTF(descriptor.key())
        }

        @Synchronized
        fun writeFrame(ptsUs: Long, faces: List<PreparedFaceCache>) {
            check(!finished) { "缓存写入器已关闭" }
            out.writeLong(ptsUs)
            out.writeInt(faces.size)
            for (face in faces) writeFace(out, face)
            frameCount++
        }

        @Synchronized
        fun finish() {
            if (finished) return
            out.writeLong(END_MARKER)
            out.writeInt(frameCount)
            out.flush()
            out.close()
            if (finalFile.exists()) finalFile.delete()
            if (!tempFile.renameTo(finalFile)) {
                tempFile.copyTo(finalFile, overwrite = true)
                tempFile.delete()
            }
            finished = true
        }

        @Synchronized
        fun abort() {
            if (finished) return
            runCatching { out.close() }
            tempFile.delete()
            finished = true
        }
    }

    class Reader(file: File, descriptor: VideoCacheDescriptor) {
        private val input = DataInputStream(InflaterInputStream(BufferedInputStream(FileInputStream(file), 1 shl 20), Inflater(), 1 shl 20))
        private var seenFrames = 0
        private var ended = false

        init {
            try {
                val magic = input.readInt()
                if (magic != MAGIC) throw CacheMismatchException("缓存文件格式不匹配")
                val key = input.readUTF()
                if (key != descriptor.key()) throw CacheMismatchException("视频缓存与当前视频/模型/参数不匹配")
            } catch (t: Throwable) {
                runCatching { input.close() }
                throw t
            }
        }

        @Synchronized
        fun readFrame(expectedPtsUs: Long): List<PreparedFaceCache> = try {
            if (ended) throw CacheMismatchException("缓存帧数不足")
            val pts = input.readLong()
            if (pts == END_MARKER) {
                val count = input.readInt()
                ended = true
                if (count != seenFrames) throw CacheMismatchException("缓存帧计数损坏")
                throw CacheMismatchException("缓存帧数少于当前视频帧数")
            }
            if (kotlin.math.abs(pts - expectedPtsUs) > 2_000L) {
                throw CacheMismatchException("视频时间戳与缓存不一致，已停止复用以避免错帧")
            }
            val count = input.readInt()
            if (count !in 0..16) throw CacheMismatchException("缓存人脸数量异常")
            val faces = ArrayList<PreparedFaceCache>(count)
            repeat(count) { faces.add(readFace(input)) }
            seenFrames++
            faces
        } catch (e: CacheMismatchException) {
            throw e
        } catch (e: Exception) {
            throw CacheMismatchException("缓存读取失败，需要重新分析：${e.message}")
        }

        @Synchronized
        fun verifyFinished(expectedFrames: Int) {
            try {
                if (ended) throw CacheMismatchException("缓存结束标记位置错误")
                val marker = input.readLong()
                if (marker != END_MARKER) throw CacheMismatchException("缓存中存在多余帧")
                val count = input.readInt()
                ended = true
                if (count != expectedFrames || seenFrames != expectedFrames) {
                    throw CacheMismatchException("缓存帧数不匹配")
                }
            } catch (e: CacheMismatchException) {
                throw e
            } catch (e: Exception) {
                throw CacheMismatchException("缓存结束校验失败，需要重新分析：${e.message}")
            }
        }

        fun close() { runCatching { input.close() } }
    }

    private fun writeFace(out: DataOutputStream, f: PreparedFaceCache) {
        require(f.size in 64..512)
        require(f.targetHwc.size == f.size * f.size * 3)
        require(f.affine.size == 4 && f.selfKps.size == 10)
        out.writeInt(f.size)
        out.writeInt(f.targetHwc.size)
        out.write(f.targetHwc)
        for (v in f.affine) out.writeFloat(v)
        val mask = f.occlusionMask
        out.writeInt(mask?.size ?: 0)
        if (mask != null) out.write(mask)
        for (v in f.selfKps) out.writeFloat(v)
        out.writeInt(f.othersKps.size)
        for (other in f.othersKps) {
            require(other.size == 10)
            for (v in other) out.writeFloat(v)
        }
        out.writeFloat(f.gate)
    }

    private fun readFace(input: DataInputStream): PreparedFaceCache {
        val size = input.readInt()
        if (size !in 64..512) throw CacheMismatchException("缓存裁剪尺寸异常")
        val expected = size * size * 3
        val len = input.readInt()
        if (len != expected) throw CacheMismatchException("缓存人脸裁剪长度异常")
        val crop = ByteArray(len)
        input.readFully(crop)
        val affine = FloatArray(4) { input.readFloat() }
        val maskLen = input.readInt()
        if (maskLen != 0 && maskLen != 256 * 256) throw CacheMismatchException("缓存遮挡蒙版尺寸异常")
        val mask = if (maskLen > 0) ByteArray(maskLen).also { input.readFully(it) } else null
        val self = FloatArray(10) { input.readFloat() }
        val otherCount = input.readInt()
        if (otherCount !in 0..16) throw CacheMismatchException("缓存其他人脸数量异常")
        val others = ArrayList<FloatArray>(otherCount)
        repeat(otherCount) { others.add(FloatArray(10) { input.readFloat() }) }
        val gate = input.readFloat().coerceIn(0f, 1f)
        return PreparedFaceCache(size, crop, affine, mask, self, others, gate)
    }
}
