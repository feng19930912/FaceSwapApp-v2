package com.local.faceswap

enum class SwapKind {
    INSWAPPER,
    SIMSWAP
}

data class SwapModelSpec(
    val id: String,
    val name: String,
    val label: String,
    val file: String,
    val size: Int,
    val kind: SwapKind,
    val sizeHintMb: Int
)

object SwapModels {
    val INSWAPPER_128 = SwapModelSpec(
        id = "inswapper_128",
        name = "InSwapper 128",
        label = "InSwapper 128 (经典全精度)",
        file = "inswapper_128.onnx",
        size = 128,
        kind = SwapKind.INSWAPPER,
        sizeHintMb = 520
    )

    val SIMSWAP_224 = SwapModelSpec(
        id = "simswap_224",
        name = "SimSwap 224",
        label = "SimSwap 224 (轻量高效端侧版)",
        file = "simswap_224.onnx",
        size = 224,
        kind = SwapKind.SIMSWAP,
        sizeHintMb = 100
    )

    val DEFAULT = SIMSWAP_224

    val ALL = listOf(SIMSWAP_224, INSWAPPER_128)
}
