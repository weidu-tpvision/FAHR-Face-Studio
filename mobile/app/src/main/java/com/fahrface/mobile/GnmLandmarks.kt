package com.fahrface.mobile

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.os.SystemClock
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.graphics.asImageBitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

internal data class GnmMesh(val crop: ImageBitmap, val points: FloatArray, val elapsedMs: Long)

internal object GnmLandmarks {
    const val SIZE = 448
    const val COUNT = 729
    private val lock = Mutex()

    // Edge XXS metadata specifies FIT_ASPECT_RATIO, 20% expansion and constant padding.
    // Display the same crop used for prediction so the output stays in ROI pixels.
    private fun crop(image: Bitmap, box: IntArray): Bitmap {
        val (x, y, w, h) = box
        require(w > 0 && h > 0) { "Invalid face crop" }
        val scale = SIZE / (maxOf(w, h) * 1.2f)
        val matrix = Matrix().apply {
            setScale(scale, scale)
            // Android samples at pixel centers (n + 0.5), OpenCV at n.
            postTranslate(
                SIZE / 2f + 0.5f - (x + w / 2f + 0.5f) * scale,
                SIZE / 2f + 0.5f - (y + h / 2f + 0.5f) * scale
            )
        }
        val output = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        Canvas(output).apply {
            drawColor(android.graphics.Color.BLACK)
            drawBitmap(image, matrix, Paint(Paint.FILTER_BITMAP_FLAG))
        }
        return output
    }

    private fun rgb(bitmap: Bitmap): ByteBuffer {
        val pixels = IntArray(SIZE * SIZE)
        bitmap.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        val bytes = ByteBuffer.allocateDirect(pixels.size * 3).order(ByteOrder.nativeOrder())
        for (pixel in pixels) {
            bytes.put((pixel shr 16).toByte())
            bytes.put((pixel shr 8).toByte())
            bytes.put(pixel.toByte())
        }
        bytes.rewind()
        return bytes
    }

    suspend fun predict(context: Context, image: ImageBitmap, box: IntArray): GnmMesh =
        withContext(Dispatchers.Default) {
            lock.withLock {
                val start = SystemClock.elapsedRealtime()
                val bitmap = crop(image.asAndroidBitmap(), box)
                val model = context.assets.openFd("gnm_edge_xxs.tflite").use { asset ->
                    FileInputStream(asset.fileDescriptor).channel.use { channel ->
                        channel.map(FileChannel.MapMode.READ_ONLY, asset.startOffset, asset.declaredLength)
                    }
                }
                val coords = ByteBuffer.allocateDirect(COUNT * 2 * 4).order(ByteOrder.nativeOrder())
                val options = Interpreter.Options().apply { setNumThreads(3) }
                Interpreter(model, options).use { interpreter ->
                    val index = interpreter.getOutputIndex("landmarks_pixel")
                    check(interpreter.getOutputTensor(index).shape().contentEquals(intArrayOf(1, COUNT, 2)))
                    interpreter.runForMultipleInputsOutputs(arrayOf(rgb(bitmap)), mapOf(index to coords))
                }
                val points = FloatArray(COUNT * 2)
                coords.rewind()
                coords.asFloatBuffer().get(points)
                check(points.all { it.isFinite() }) { "Invalid landmark coordinates" }
                GnmMesh(bitmap.asImageBitmap(), points, SystemClock.elapsedRealtime() - start)
            }
        }
}
