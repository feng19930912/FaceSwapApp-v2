package com.local.faceswap

enum class SwapKind { HYPERSWAP, INSWAPPER }

/** 一个可选的换脸模型。HYPERSWAP：256 输入、[-1,1]；INSWAPPER：128 输入、[0,1]，身份向量要先乘模型自带的 emap 矩阵。 */
class SwapModelSpec(
    val id: String,
    val file: String,
    val repo: String,
    val minBytes: Long,
    val size: Int,
    val kind: SwapKind,
    val label: String
)

object SwapModels {
    val ALL = listOf(
        SwapModelSpec("hyperswap_1a_256", "hyperswap_1a_256.onnx", "facefusion/models-3.3.0", 300_000_000L, 256,
            SwapKind.HYPERSWAP, "HyperSwap 1a（256，约403MB，画质好、较慢，默认）"),
        SwapModelSpec("hyperswap_1b_256", "hyperswap_1b_256.onnx", "facefusion/models-3.3.0", 300_000_000L, 256,
            SwapKind.HYPERSWAP, "HyperSwap 1b（256，约403MB，同系列另一版本）"),
        SwapModelSpec("hyperswap_1c_256", "hyperswap_1c_256.onnx", "facefusion/models-3.3.0", 300_000_000L, 256,
            SwapKind.HYPERSWAP, "HyperSwap 1c（256，约403MB，同系列另一版本）"),
        SwapModelSpec("inswapper_128_fp16", "inswapper_128_fp16.onnx", "facefusion/models-3.0.0", 270_000_000L, 128,
            SwapKind.INSWAPPER, "InSwapper 128 fp16（128，约278MB，更快、画面偏软，试验）")
    )

    val DEFAULT = ALL[0]

    fun byId(id: String?): SwapModelSpec = ALL.firstOrNull { it.id == id } ?: DEFAULT
}
