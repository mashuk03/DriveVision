package com.drivevision

import android.content.Context
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer

/** One LiteRT environment per process; it loads the GPU accelerator library once. */
internal val liteRtEnvironment: Environment by lazy { Environment.create() }

/**
 * Thin wrapper around a LiteRT [CompiledModel] with pre-allocated, reused tensor buffers.
 *
 * The GPU is requested on its own (no CPU accelerator inside the same graph), so when
 * [accelerator] reports GPU the entire graph runs on the GPU. Only if GPU compilation fails
 * does it retry on CPU, and [accelerator] exposes that so the UI can flag it.
 *
 * Must be created, run and closed on the same single background thread.
 */
class LiteRtModel(context: Context, assetName: String, inputElements: Int) : AutoCloseable {

    val accelerator: Accelerator
    private val model: CompiledModel
    private val inputs = mutableListOf<TensorBuffer>()
    val outputs = mutableListOf<TensorBuffer>()

    init {
        val gpu = runCatching {
            CompiledModel.create(context.assets, assetName, CompiledModel.Options(Accelerator.GPU), liteRtEnvironment)
        }.onFailure { Log.e(TAG, "$assetName: GPU compilation failed, falling back to CPU", it) }.getOrNull()

        model = gpu ?: CompiledModel.create(
            context.assets, assetName, CompiledModel.Options(Accelerator.CPU), liteRtEnvironment
        )
        accelerator = if (gpu != null) Accelerator.GPU else Accelerator.CPU

        try {
            inputs += model.createInputBuffers()
            outputs += model.createOutputBuffers()
            // Warm-up: the first GPU run compiles the shaders.
            run(FloatArray(inputElements))
            outputs.forEach { it.readFloat() }
        } catch (e: Exception) {
            close()
            throw e
        }
        Log.i(TAG, "$assetName loaded on $accelerator")
    }

    /** Enqueues inference. GPU work is async: time it together with the output reads. */
    fun run(input: FloatArray) {
        inputs[0].writeFloat(input)
        model.run(inputs, outputs)
    }

    override fun close() {
        (inputs + outputs).forEach { runCatching { it.close() } }
        inputs.clear()
        outputs.clear()
        model.close()
    }

    private companion object {
        const val TAG = "DriveVision"
    }
}
