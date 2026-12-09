package com.local.faceswap

enum class SwapKind { HYPERSWAP, INSWAPPER, SIMSWAP }

class SwapModelSpec(
    val id: String,
    val file: String,
    val repo: String,
    val minBytes: Long,
    val size: Int,
    val kind: SwapKind,
    val label: String,
    /** 对齐用的人脸模板（5 点，归一化坐标）。 */
    val template: FloatArray = Align.ARCFACE_128,
    /** 输入归一化：(像素/255 - mean) / std。SimSwap 用 ImageNet 的均值和标准差。 */
    val mean: FloatArray = floatArrayOf(0f, 0f, 0f),
    val std: FloatArray = floatArrayOf(1f, 1f, 1f)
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
            SwapKind.INSWAPPER, "InSwapper 128 fp16（128，约278MB，更快、画面偏软，试验）"),
        SwapModelSpec("inswapper_128", "inswapper_128.onnx", "facefusion/models-3.0.0", 500_000_000L, 128,
            SwapKind.INSWAPPER, "InSwapper 128 fp32（128，约555MB，fp32；fp16 版在手机 CPU 上很慢，这个可能快些，试验）"),
        SwapModelSpec("simswap_256", "simswap_256.onnx", "facefusion/models-3.0.0", 200_000_000L, 256,
            SwapKind.SIMSWAP, "SimSwap 256（约220MB，需要 SimSwap 身份转换模型，试验）",
            template = Align.ARCFACE_112_V1,
            mean = floatArrayOf(0.485f, 0.456f, 0.406f),
            std = floatArrayOf(0.229f, 0.224f, 0.225f))
    )

    val DEFAULT = ALL[0]

    fun byId(id: String?): SwapModelSpec = ALL.firstOrNull { it.id == id } ?: DEFAULT
}
