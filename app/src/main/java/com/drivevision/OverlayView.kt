package com.drivevision

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.util.TypedValue
import android.view.View
import kotlin.math.min

/** Draws the segmentation mask and detection boxes on top of a FIT_CENTER camera preview. */
class OverlayView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null
) : View(context, attrs) {

    private var mask: Bitmap? = null
    private var detections: List<Detection> = emptyList()
    private var frameW = 0
    private var frameH = 0

    private val maskPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 4f * resources.displayMetrics.density / 1.5f
    }
    private val labelBg = Paint().apply { style = Paint.Style.FILL }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.BLACK
        textSize = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 14f, resources.displayMetrics)
        isFakeBoldText = true
    }
    private val content = RectF()
    private val r = RectF()

    fun update(mask: Bitmap?, detections: List<Detection>, frameW: Int, frameH: Int) {
        this.mask = mask
        this.detections = detections
        this.frameW = frameW
        this.frameH = frameH
        contentDescription = detections.groupingBy { it.label }.eachCount()
            .entries.joinToString { "${it.value} ${it.key}" }.ifEmpty { "No objects detected" }
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (frameW == 0 || frameH == 0) return

        // Same fit-center mapping as PreviewView.ScaleType.FIT_CENTER.
        val s = min(width.toFloat() / frameW, height.toFloat() / frameH)
        val ox = (width - frameW * s) / 2f
        val oy = (height - frameH * s) / 2f
        content.set(ox, oy, ox + frameW * s, oy + frameH * s)

        mask?.let { canvas.drawBitmap(it, null, content, maskPaint) }

        for (d in detections) {
            val color = COLORS[d.label] ?: Color.WHITE
            boxPaint.color = color
            labelBg.color = color
            r.set(ox + d.box.left * s, oy + d.box.top * s, ox + d.box.right * s, oy + d.box.bottom * s)
            canvas.drawRect(r, boxPaint)
            val text = "${d.label} ${(d.score * 100).toInt()}%"
            val tw = textPaint.measureText(text)
            val th = textPaint.textSize
            val top = (r.top - th - 8f).coerceAtLeast(content.top)
            canvas.drawRect(r.left, top, r.left + tw + 12f, top + th + 8f, labelBg)
            canvas.drawText(text, r.left + 6f, top + th, textPaint)
        }
    }

    private companion object {
        val COLORS = mapOf(
            "person" to Color.rgb(255, 214, 0),
            "bicycle" to Color.rgb(0, 229, 255),
            "car" to Color.rgb(41, 121, 255),
            "bus" to Color.rgb(255, 145, 0),
            "truck" to Color.rgb(213, 0, 249),
        )
    }
}
