package com.local.faceswap

import android.view.ViewGroup
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import kotlin.math.min

class FaceSelectionView(
    context: Context,
    private val bitmap: Bitmap,
    private val faces: List<RectF>
) : View(context) {

    var selectedIndex: Int = -1
        private set

    var onSelectionChanged: ((Int) -> Unit)? = null

    private val bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)

    private val normalBoxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.YELLOW
        style = Paint.Style.STROKE
        strokeWidth = dp(3f)
    }

    private val selectedBoxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = dp(4f)
    }

    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = dp(16f)
        style = Paint.Style.FILL
    }

    private val labelBackgroundPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(190, 0, 0, 0)
        style = Paint.Style.FILL
    }

    private val imageRect = RectF()
    private val mappedFaceRects = mutableListOf<RectF>()

    init {
        val density = resources.displayMetrics.density
        layoutParams = LayoutParams(
            LayoutParams.MATCH_PARENT,
            (420f * density).toInt()
        )
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val scale = min(
            width.toFloat() / bitmap.width,
            height.toFloat() / bitmap.height
        )

        val drawWidth = bitmap.width * scale
        val drawHeight = bitmap.height * scale
        val left = (width - drawWidth) / 2f
        val top = (height - drawHeight) / 2f

        imageRect.set(left, top, left + drawWidth, top + drawHeight)
        canvas.drawBitmap(bitmap, null, imageRect, bitmapPaint)

        mappedFaceRects.clear()

        for (index in faces.indices) {
            val face = faces[index]

            val mapped = RectF(
                imageRect.left + face.left * scale,
                imageRect.top + face.top * scale,
                imageRect.left + face.right * scale,
                imageRect.top + face.bottom * scale
            )

            mappedFaceRects.add(mapped)

            val paint = if (index == selectedIndex) {
                selectedBoxPaint
            } else {
                normalBoxPaint
            }

            canvas.drawRect(mapped, paint)

            val label = "人脸 ${index + 1}"
            val labelWidth = labelPaint.measureText(label) + dp(16f)
            val labelHeight = dp(28f)
            val labelTop = (mapped.top - labelHeight).coerceAtLeast(0f)

            canvas.drawRect(
                mapped.left,
                labelTop,
                mapped.left + labelWidth,
                labelTop + labelHeight,
                labelBackgroundPaint
            )

            canvas.drawText(
                label,
                mapped.left + dp(8f),
                labelTop + dp(20f),
                labelPaint
            )
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.action != MotionEvent.ACTION_UP) {
            return true
        }

        for (index in mappedFaceRects.indices.reversed()) {
            if (mappedFaceRects[index].contains(event.x, event.y)) {
                selectedIndex = index
                invalidate()
                onSelectionChanged?.invoke(index)
                return true
            }
        }

        return true
    }

    private fun dp(value: Float): Float {
        return value * resources.displayMetrics.density
    }
}
