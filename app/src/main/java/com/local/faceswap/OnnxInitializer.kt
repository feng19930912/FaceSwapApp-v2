package com.local.faceswap

import java.io.EOFException
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * 从 .onnx 文件里读“最后一个 initializer”（权重张量），不用把几百 MB 的模型整个读进内存。
 * InSwapper 的身份转换矩阵 emap（512x512）就是模型里最后一个 initializer。
 * 只实现了 ONNX protobuf 里用到的那几个字段：ModelProto.graph(7) -> GraphProto.initializer(5) -> TensorProto。
 */
object OnnxInitializer {
    class Tensor(val dims: List<Long>, val data: FloatArray)

    private class R(val raf: RandomAccessFile) {
        var pos = 0L
        fun seek(p: Long) {
            raf.seek(p)
            pos = p
        }

        fun byte(): Int {
            val b = raf.read()
            if (b < 0) throw EOFException()
            pos++
            return b
        }

        fun varint(): Long {
            var shift = 0
            var r = 0L
            while (true) {
                val b = byte()
                r = r or ((b and 0x7F).toLong() shl shift)
                if (b and 0x80 == 0) return r
                shift += 7
                if (shift > 63) throw IllegalStateException("varint 过长")
            }
        }

        fun str(len: Int): String {
            val b = ByteArray(len)
            raf.readFully(b)
            pos += len
            return String(b, Charsets.UTF_8)
        }

        /** 跳过一个字段的内容（tag 已读）。 */
        fun skip(wireType: Int) {
            when (wireType) {
                0 -> varint()
                1 -> seek(pos + 8)
                2 -> {
                    val len = varint()
                    seek(pos + len)
                }
                5 -> seek(pos + 4)
                else -> throw IllegalStateException("不支持的 protobuf 类型 $wireType")
            }
        }
    }

    /**
     * 在所有 initializer 里找形状正好是 [rows, cols] 的那一个（InSwapper 的 emap 是 512x512）。
     * 不再假设它是“最后一个”：fp16 版本转换后，最后一个 initializer 不一定还是 emap。
     * 扫描时只看每个张量的形状，不会把几百 MB 的权重读进内存。找不到返回 null。
     */
    fun findMatrix(file: File, rows: Long, cols: Long): Tensor? {
        RandomAccessFile(file, "r").use { raf ->
            val r = R(raf)
            val fileLen = raf.length()

            var gStart = -1L
            var gEnd = -1L
            r.seek(0)
            while (r.pos < fileLen) {
                val tag = r.varint()
                val field = (tag ushr 3).toInt()
                val wt = (tag and 7).toInt()
                if (field == 7 && wt == 2) {
                    val len = r.varint()
                    gStart = r.pos
                    gEnd = r.pos + len
                    r.seek(gEnd)
                } else {
                    r.skip(wt)
                }
            }
            if (gStart < 0) return null

            r.seek(gStart)
            while (r.pos < gEnd) {
                val tag = r.varint()
                val field = (tag ushr 3).toInt()
                val wt = (tag and 7).toInt()
                if (field == 5 && wt == 2) {
                    val len = r.varint()
                    val tStart = r.pos
                    val tEnd = r.pos + len
                    val found = readIfMatrix(raf, r, tStart, tEnd, rows, cols)
                    if (found != null) return found
                    r.seek(tEnd)
                } else {
                    r.skip(wt)
                }
            }
            return null
        }
    }

    /** 在 [start,end) 范围内找第一个 length-delimited 字段 target，返回其内容范围 [from,to)。 */
    private fun findSub(r: R, start: Long, end: Long, target: Int): LongArray? {
        r.seek(start)
        while (r.pos < end) {
            val tag = r.varint()
            val field = (tag ushr 3).toInt()
            val wt = (tag and 7).toInt()
            if (field == target && wt == 2) {
                val len = r.varint()
                return longArrayOf(r.pos, r.pos + len)
            }
            r.skip(wt)
        }
        return null
    }

    /** 读一个输入/输出（ValueInfoProto）的第 0 维；如果它是有名字的动态维度（如 batch），返回名字，否则 null。 */
    private fun firstDimName(r: R, s: Long, e: Long): String? {
        val type = findSub(r, s, e, 2) ?: return null
        val tensor = findSub(r, type[0], type[1], 1) ?: return null
        val shape = findSub(r, tensor[0], tensor[1], 2) ?: return null
        val dim0 = findSub(r, shape[0], shape[1], 1) ?: return null
        r.seek(dim0[0])
        while (r.pos < dim0[1]) {
            val tag = r.varint()
            val field = (tag ushr 3).toInt()
            val wt = (tag and 7).toInt()
            if (field == 2 && wt == 2) {
                val len = r.varint().toInt()
                return r.str(len)
            }
            r.skip(wt)
        }
        return null
    }

    /**
     * 找出模型所有输入、输出里“第 0 维（批大小）是动态的”维度名字。
     * 高通 NPU 不接受动态形状，把这些维度固定成 1 就能上 NPU。出任何问题都返回空集合。
     */
    fun dynamicBatchNames(file: File): Set<String> {
        val names = LinkedHashSet<String>()
        try {
            RandomAccessFile(file, "r").use { raf ->
                val r = R(raf)
                val fileLen = raf.length()
                var gStart = -1L
                var gEnd = -1L
                r.seek(0)
                while (r.pos < fileLen) {
                    val tag = r.varint()
                    val field = (tag ushr 3).toInt()
                    val wt = (tag and 7).toInt()
                    if (field == 7 && wt == 2) {
                        val len = r.varint()
                        gStart = r.pos
                        gEnd = r.pos + len
                        r.seek(gEnd)
                    } else {
                        r.skip(wt)
                    }
                }
                if (gStart < 0) return emptySet()
                r.seek(gStart)
                while (r.pos < gEnd) {
                    val tag = r.varint()
                    val field = (tag ushr 3).toInt()
                    val wt = (tag and 7).toInt()
                    if ((field == 11 || field == 12) && wt == 2) {
                        val len = r.varint()
                        val s = r.pos
                        val e = r.pos + len
                        firstDimName(r, s, e)?.let { names.add(it) }
                        r.seek(e)
                    } else {
                        r.skip(wt)
                    }
                }
            }
        } catch (_: Throwable) {
        }
        return names
    }

    private fun readIfMatrix(raf: RandomAccessFile, r: R, tStart: Long, tEnd: Long, rows: Long, cols: Long): Tensor? {
        val dims = ArrayList<Long>()
        var dataType = 0
        var rawPos = -1L
        var rawLen = 0L
        var floatPos = -1L
        var floatLen = 0L
        r.seek(tStart)
        while (r.pos < tEnd) {
            val tag = r.varint()
            val field = (tag ushr 3).toInt()
            val wt = (tag and 7).toInt()
            when {
                field == 1 && wt == 0 -> dims.add(r.varint())
                field == 1 && wt == 2 -> {
                    val len = r.varint()
                    val end = r.pos + len
                    while (r.pos < end) dims.add(r.varint())
                }
                field == 2 && wt == 0 -> dataType = r.varint().toInt()
                field == 9 && wt == 2 -> {
                    rawLen = r.varint()
                    rawPos = r.pos
                    r.seek(rawPos + rawLen)
                }
                field == 4 && wt == 2 -> {
                    floatLen = r.varint()
                    floatPos = r.pos
                    r.seek(floatPos + floatLen)
                }
                else -> r.skip(wt)
            }
        }
        if (dims.size != 2 || dims[0] != rows || dims[1] != cols) return null

        val count = (rows * cols).toInt()
        if (rawPos >= 0) {
            val b = ByteArray(rawLen.toInt())
            r.seek(rawPos)
            raf.readFully(b)
            r.pos += b.size
            val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
            val data = when (dataType) {
                1 -> FloatArray(count) { bb.getFloat(it * 4) }
                10 -> FloatArray(count) { android.util.Half.toFloat(bb.getShort(it * 2)) }
                16 -> FloatArray(count) { java.lang.Float.intBitsToFloat((bb.getShort(it * 2).toInt() and 0xFFFF) shl 16) }
                11 -> FloatArray(count) { bb.getDouble(it * 8).toFloat() }
                else -> throw IllegalStateException("emap 的数据类型不支持（$dataType）")
            }
            return Tensor(dims, data)
        }
        if (floatPos >= 0) {
            val b = ByteArray(floatLen.toInt())
            r.seek(floatPos)
            raf.readFully(b)
            r.pos += b.size
            val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
            return Tensor(dims, FloatArray(count) { bb.getFloat(it * 4) })
        }
        return null
    }

    fun readLast(file: File): Tensor {
        RandomAccessFile(file, "r").use { raf ->
            val r = R(raf)
            val fileLen = raf.length()

            // 1) 顶层找 graph（字段 7）
            var gStart = -1L
            var gEnd = -1L
            r.seek(0)
            while (r.pos < fileLen) {
                val tag = r.varint()
                val field = (tag ushr 3).toInt()
                val wt = (tag and 7).toInt()
                if (field == 7 && wt == 2) {
                    val len = r.varint()
                    gStart = r.pos
                    gEnd = r.pos + len
                    r.seek(gEnd)
                } else {
                    r.skip(wt)
                }
            }
            if (gStart < 0) throw IllegalStateException("模型文件里没找到 graph")

            // 2) graph 里找最后一个 initializer（字段 5）
            var tStart = -1L
            var tEnd = -1L
            r.seek(gStart)
            while (r.pos < gEnd) {
                val tag = r.varint()
                val field = (tag ushr 3).toInt()
                val wt = (tag and 7).toInt()
                if (field == 5 && wt == 2) {
                    val len = r.varint()
                    tStart = r.pos
                    tEnd = r.pos + len
                    r.seek(tEnd)
                } else {
                    r.skip(wt)
                }
            }
            if (tStart < 0) throw IllegalStateException("模型文件里没找到 initializer")

            // 3) 解析这个 TensorProto
            val dims = ArrayList<Long>()
            var dataType = 0
            var raw: ByteArray? = null
            var floats: FloatArray? = null
            r.seek(tStart)
            while (r.pos < tEnd) {
                val tag = r.varint()
                val field = (tag ushr 3).toInt()
                val wt = (tag and 7).toInt()
                when {
                    field == 1 && wt == 0 -> dims.add(r.varint())
                    field == 1 && wt == 2 -> {
                        val len = r.varint()
                        val end = r.pos + len
                        while (r.pos < end) dims.add(r.varint())
                    }
                    field == 2 && wt == 0 -> dataType = r.varint().toInt()
                    field == 9 && wt == 2 -> {
                        val len = r.varint().toInt()
                        val b = ByteArray(len)
                        raf.readFully(b)
                        r.pos += len
                        raw = b
                    }
                    field == 4 && wt == 2 -> {
                        val len = r.varint().toInt()
                        val b = ByteArray(len)
                        raf.readFully(b)
                        r.pos += len
                        val fb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                        floats = FloatArray(fb.remaining()).also { fb.get(it) }
                    }
                    else -> r.skip(wt)
                }
            }

            val data: FloatArray = when {
                floats != null -> floats
                raw != null && dataType == 1 -> {
                    val fb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                    FloatArray(fb.remaining()).also { fb.get(it) }
                }
                raw != null && dataType == 10 -> {
                    val sb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                    FloatArray(sb.remaining()) { i -> android.util.Half.toFloat(sb.get(i)) }
                }
                else -> throw IllegalStateException("initializer 的数据类型不支持（$dataType）")
            }
            return Tensor(dims, data)
        }
    }
}
