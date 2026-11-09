package com.drivevision

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import kotlin.math.max
import kotlin.math.min

data class Detection(val label: String, val classId: Int, val score: Float, val box: RectF)

/**
 * YOLO26n (COCO, official Ultralytics LiteRT export) restricted to road-user classes.
 *
 * Contract (verified with tools/inspect_models.py):
 *   input  [1, 3, 640, 640] float32, RGB / 255, NCHW, letterboxed (pad 114)
 *   output [1, 84, 8400]  rows 0..3 = cx, cy, w, h normalised to the 640 input,
 *                         rows 4..83 = sigmoid class scores
 */
class YoloDetector(context: Context) : AutoCloseable {

    private val model = LiteRtModel(context, "yolo26n.tflite", 3 * SIZE * SIZE)
    val accelerator get() = model.accelerator

    private val input = FloatArray(3 * SIZE * SIZE)
    private val pixels = IntArray(SIZE * SIZE)
    private val letterbox = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(letterbox)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val bestScore = FloatArray(ANCHORS)
    private val bestClass = IntArray(ANCHORS)
    private val dst = RectF()

    fun detect(frame: Bitmap, confThreshold: Float = 0.40f, iouThreshold: Float = 0.5f): List<Detection> {
        // Letterbox the frame into 640x640, keeping the aspect ratio.
        val scale = min(SIZE.toFloat() / frame.width, SIZE.toFloat() / frame.height)
        val nw = frame.width * scale
        val nh = frame.height * scale
        val padX = (SIZE - nw) / 2f
        val padY = (SIZE - nh) / 2f
        canvas.drawColor(Color.rgb(114, 114, 114))
        dst.set(padX, padY, padX + nw, padY + nh)
        canvas.drawBitmap(frame, null, dst, paint)
        letterbox.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        toNchw(pixels, input, SIZE * SIZE)

        model.run(input)
        val out = model.outputs[0].readFloat() // [84 * 8400], channel-major

        // Best class per anchor (argmax over all 80 COCO classes, then keep only our 5).
        bestScore.fill(0f)
        for (c in 0 until NUM_CLASSES) {
            val base = (4 + c) * ANCHORS
            for (i in 0 until ANCHORS) {
                val s = out[base + i]
                if (s > bestScore[i]) {
                    bestScore[i] = s
                    bestClass[i] = c
                }
            }
        }

        val candidates = ArrayList<Detection>()
        for (i in 0 until ANCHORS) {
            val s = bestScore[i]
            if (s < confThreshold) continue
            val label = KEEP[bestClass[i]] ?: continue
            val cx = out[i] * SIZE
            val cy = out[ANCHORS + i] * SIZE
            val w = out[2 * ANCHORS + i] * SIZE
            val h = out[3 * ANCHORS + i] * SIZE
            val box = RectF(
                ((cx - w / 2 - padX) / scale).coerceIn(0f, frame.width.toFloat()),
                ((cy - h / 2 - padY) / scale).coerceIn(0f, frame.height.toFloat()),
                ((cx + w / 2 - padX) / scale).coerceIn(0f, frame.width.toFloat()),
                ((cy + h / 2 - padY) / scale).coerceIn(0f, frame.height.toFloat()),
            )
            candidates += Detection(label, bestClass[i], s, box)
        }
        return nms(candidates, iouThreshold)
    }

    private fun nms(dets: List<Detection>, iouThreshold: Float): List<Detection> {
        val sorted = dets.sortedByDescending { it.score }
        val kept = ArrayList<Detection>()
        for (d in sorted) {
            if (kept.size >= MAX_DETECTIONS) break
            if (kept.none { it.classId == d.classId && iou(it.box, d.box) > iouThreshold }) kept += d
        }
        return kept
    }

    private fun iou(a: RectF, b: RectF): Float {
        val iw = max(0f, min(a.right, b.right) - max(a.left, b.left))
        val ih = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
        val inter = iw * ih
        val union = a.width() * a.height() + b.width() * b.height() - inter
        return if (union <= 0f) 0f else inter / union
    }

    override fun close() = model.close()

    companion object {
        const val SIZE = 640
        private const val ANCHORS = 8400
        private const val NUM_CLASSES = 80
        private const val MAX_DETECTIONS = 100

        /** COCO class id -> label for the classes this app reports. */
        val KEEP = mapOf(0 to "person", 1 to "bicycle", 2 to "car", 5 to "bus", 7 to "truck")
    }
}

/** ARGB pixels -> planar RGB float in [0, 1] (NCHW). */
internal fun toNchw(pixels: IntArray, out: FloatArray, plane: Int) {
    val inv = 1f / 255f
    for (i in 0 until plane) {
        val p = pixels[i]
        out[i] = (p shr 16 and 0xFF) * inv
        out[plane + i] = (p shr 8 and 0xFF) * inv
        out[2 * plane + i] = (p and 0xFF) * inv
    }
}
