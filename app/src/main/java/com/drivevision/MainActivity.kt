package com.drivevision

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.WindowManager
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.ai.edge.litert.Accelerator
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlay: OverlayView
    private lateinit var hud: TextView

    /** Single thread that owns both LiteRT models: create, run and close all happen here. */
    private val inference: ExecutorService = Executors.newSingleThreadExecutor()
    private var detector: YoloDetector? = null
    private var segmenter: RoadSegmenter? = null
    private var loadError: String? = null

    private var lastFrameTs = 0L
    private var fps = 0f

    private val requestPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera()
            else Toast.makeText(this, R.string.camera_permission_denied, Toast.LENGTH_LONG).show()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        previewView = findViewById(R.id.preview)
        overlay = findViewById(R.id.overlay)
        hud = findViewById(R.id.hud)
        hud.text = "Loading models on GPU…"

        inference.execute(::loadModels)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun loadModels() {
        try {
            detector = YoloDetector(applicationContext)
            segmenter = RoadSegmenter(applicationContext)
            Log.i(TAG, "Models ready: detector=${detector?.accelerator} segmenter=${segmenter?.accelerator}")
            runSelfTestIfRequested()
        } catch (e: Exception) {
            Log.e(TAG, "Model loading failed", e)
            loadError = e.message ?: e.javaClass.simpleName
            runOnUiThread { hud.text = "Model load failed: $loadError" }
        }
    }

    /**
     * Debug aid: `adb shell am start -n com.drivevision/.MainActivity --es selftest <file>` runs both
     * models once on <file> from getExternalFilesDir(null) and logs the results, so on-device GPU
     * output can be compared with tools/reference_check.py.
     */
    private fun runSelfTestIfRequested() {
        val name = intent.getStringExtra("selftest") ?: return
        val file = java.io.File(getExternalFilesDir(null), name)
        val bmp = android.graphics.BitmapFactory.decodeFile(file.path) ?: run {
            Log.e(TAG, "selftest: cannot decode ${file.path}"); return
        }
        val dets = detector!!.detect(bmp)
        segmenter!!.segment(bmp)
        Log.i(TAG, "selftest $name ${bmp.width}x${bmp.height}: ${dets.size} detections")
        dets.forEach {
            Log.i(TAG, "selftest  ${it.label} %.2f (%.0f, %.0f, %.0f, %.0f)".format(
                it.score, it.box.left, it.box.top, it.box.right, it.box.bottom))
        }
        Log.i(TAG, "selftest  drivable %.1f%% lane %.2f%%".format(segmenter!!.drivablePercent, segmenter!!.lanePercent))
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val selector16x9 = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(
                    ResolutionStrategy(Size(1280, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                )
                .build()

            val preview = Preview.Builder()
                .setResolutionSelector(selector16x9)
                .build()
                .also { it.surfaceProvider = previewView.surfaceProvider }

            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(selector16x9)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also { it.setAnalyzer(inference, ::analyze) }

            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    /** Runs on the [inference] thread. */
    private fun analyze(image: ImageProxy) {
        image.use { proxy ->
            val det = detector ?: return
            val seg = segmenter ?: return
            val frame = proxy.toBitmap().rotate(proxy.imageInfo.rotationDegrees)

            val t0 = SystemClock.elapsedRealtime()
            val detections = det.detect(frame)
            val t1 = SystemClock.elapsedRealtime()
            val mask = seg.segment(frame)
            val t2 = SystemClock.elapsedRealtime()

            val now = SystemClock.elapsedRealtime()
            if (lastFrameTs > 0) {
                val inst = 1000f / (now - lastFrameTs).coerceAtLeast(1)
                fps = if (fps == 0f) inst else fps * 0.9f + inst * 0.1f
            }
            lastFrameTs = now

            val counts = detections.groupingBy { it.label }.eachCount()
            val hudText = buildString {
                appendLine("YOLO26n detect : ${det.accelerator.label()}  ${t1 - t0} ms")
                appendLine("Road/lane seg  : ${seg.accelerator.label()}  ${t2 - t1} ms")
                appendLine("FPS ${"%.1f".format(fps)}   frame ${frame.width}x${frame.height}")
                appendLine("Drivable ${"%.0f".format(seg.drivablePercent)}%   lane ${"%.1f".format(seg.lanePercent)}%")
                append(YoloDetector.KEEP.values.joinToString("  ") { "$it:${counts[it] ?: 0}" })
            }
            val allGpu = det.accelerator == Accelerator.GPU && seg.accelerator == Accelerator.GPU
            val fw = frame.width
            val fh = frame.height
            runOnUiThread {
                overlay.update(mask, detections, fw, fh)
                hud.text = hudText
                hud.setTextColor(if (allGpu) Color.WHITE else Color.rgb(255, 82, 82))
            }
        }
    }

    private fun Accelerator.label() = if (this == Accelerator.GPU) "GPU" else "CPU (GPU unavailable)"

    private fun Bitmap.rotate(degrees: Int): Bitmap {
        if (degrees == 0) return this
        val m = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(this, 0, 0, width, height, m, true)
    }

    override fun onDestroy() {
        super.onDestroy()
        inference.execute {
            detector?.close()
            segmenter?.close()
            detector = null
            segmenter = null
        }
        inference.shutdown()
    }

    private companion object {
        const val TAG = "DriveVision"
    }
}
