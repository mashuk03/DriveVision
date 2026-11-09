package com.drivevision

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF

/**
 * TwinLiteNet (BDD100K, MIT) drivable-area + lane-line segmentation, LiteRT GPU build from
 * litert-community/TwinLiteNet-LiteRT.
 *
 * Contract (verified with tools/inspect_models.py):
 *   input   [1, 3, 360, 640] float32, RGB / 255, NCHW
 *   outputs [1, 2, 360, 640] drivable-area logits, [1, 2, 360, 640] lane-line logits
 *           pixel is positive when logit[1] > logit[0]
 */
class RoadSegmenter(context: Context) : AutoCloseable {

    private val model = LiteRtModel(context, "twinlite.tflite", 3 * PLANE)
    val accelerator get() = model.accelerator

    private val input = FloatArray(3 * PLANE)
    private val pixels = IntArray(PLANE)
    private val scaled = Bitmap.createBitmap(W, H, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(scaled)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val dst = RectF(0f, 0f, W.toFloat(), H.toFloat())

    // Double-buffered overlay so the UI thread can draw one while the next is written.
    private val masks = Array(2) { Bitmap.createBitmap(W, H, Bitmap.Config.ARGB_8888) }
    private var next = 0
    private val maskPixels = IntArray(PLANE)

    /** Coverage of the latest frame, in percent of the image. */
    var drivablePercent = 0f
        private set
    var lanePercent = 0f
        private set

    /** Returns a W x H ARGB overlay: translucent green = drivable area, red = lane markings. */
    fun segment(frame: Bitmap): Bitmap {
        canvas.drawBitmap(frame, null, dst, paint)
        scaled.getPixels(pixels, 0, W, 0, 0, W, H)
        toNchw(pixels, input, PLANE)

        model.run(input)
        val da = model.outputs[0].readFloat()
        val ll = model.outputs[1].readFloat()

        var daCount = 0
        var llCount = 0
        for (i in 0 until PLANE) {
            maskPixels[i] = when {
                ll[PLANE + i] > ll[i] -> { llCount++; LANE_COLOR }
                da[PLANE + i] > da[i] -> { daCount++; DRIVABLE_COLOR }
                else -> 0
            }
        }
        drivablePercent = 100f * daCount / PLANE
        lanePercent = 100f * llCount / PLANE

        val mask = masks[next]
        next = 1 - next
        mask.setPixels(maskPixels, 0, W, 0, 0, W, H)
        return mask
    }

    override fun close() = model.close()

    companion object {
        const val W = 640
        const val H = 360
        private const val PLANE = W * H
        private const val DRIVABLE_COLOR = 0x6600E676   // translucent green
        private const val LANE_COLOR = 0xE6FF1744.toInt() // near-opaque red
    }
}
