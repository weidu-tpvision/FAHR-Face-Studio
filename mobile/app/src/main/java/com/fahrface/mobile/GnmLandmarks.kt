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

internal data class GnmMesh(val crop: ImageBitmap, val points: FloatArray, val elapsedMs: Long, val cropToImage: Matrix)

internal object GnmLandmarks {
    const val SIZE = 448
    const val COUNT = 729
    private val lock = Mutex()

    // One instance per analysis thread. Still images use a short-lived session.
    class Session(context: Context) : java.io.Closeable {
        private val bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        val cropToImage = Matrix()
        private val canvas = Canvas(bitmap)
        private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        private val pixels = IntArray(SIZE * SIZE)
        private val rgb = ByteBuffer.allocateDirect(pixels.size * 3).order(ByteOrder.nativeOrder())
        private val coords = ByteBuffer.allocateDirect(COUNT * 2 * 4).order(ByteOrder.nativeOrder())
        private val model = context.assets.openFd("gnm_edge_xxs.tflite").use { asset ->
            FileInputStream(asset.fileDescriptor).channel.use { channel ->
                channel.map(FileChannel.MapMode.READ_ONLY, asset.startOffset, asset.declaredLength)
            }
        }
        private val interpreter = Interpreter(model, Interpreter.Options().apply { setNumThreads(3) })
        private val index = interpreter.getOutputIndex("landmarks_pixel")

        init {
            check(interpreter.getOutputTensor(index).shape().contentEquals(intArrayOf(1, COUNT, 2)))
        }

        // FIT_ASPECT_RATIO, 20% expansion, black padding. Android pixel centers
        // are at n + 0.5 while the model uses OpenCV coordinates at n.
        fun predict(image: Bitmap, box: IntArray, originalCoordinates: Boolean): FloatArray {
            val (x, y, w, h) = box
            require(w > 0 && h > 0) { "Invalid face crop" }
            val scale = SIZE / (maxOf(w, h) * 1.2f)
            val left = x + w / 2f - SIZE / (2 * scale)
            val top = y + h / 2f - SIZE / (2 * scale)
            val matrix = Matrix().apply {
                setScale(scale, scale)
                postTranslate(0.5f - (left + 0.5f) * scale, 0.5f - (top + 0.5f) * scale)
            }
            if (!originalCoordinates) check(matrix.invert(cropToImage))
            canvas.drawColor(android.graphics.Color.BLACK)
            canvas.drawBitmap(image, matrix, paint)
            bitmap.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
            rgb.clear()
            for (pixel in pixels) {
                rgb.put((pixel shr 16).toByte())
                rgb.put((pixel shr 8).toByte())
                rgb.put(pixel.toByte())
            }
            rgb.rewind()
            coords.clear()
            interpreter.runForMultipleInputsOutputs(arrayOf(rgb), mapOf(index to coords))
            val points = FloatArray(COUNT * 2)
            coords.rewind()
            coords.asFloatBuffer().get(points)
            check(points.all { it.isFinite() }) { "Invalid landmark coordinates" }
            if (originalCoordinates) {
                for (i in points.indices step 2) {
                    points[i] = left + points[i] / scale
                    points[i+1] = top + points[i+1] / scale
                }
            }
            return points
        }

        fun crop() = bitmap.asImageBitmap()
        override fun close() = interpreter.close()
    }

    suspend fun predict(context: Context, image: ImageBitmap, box: IntArray): GnmMesh =
        withContext(Dispatchers.Default) {
            lock.withLock {
                val start = SystemClock.elapsedRealtime()
                Session(context).use { session ->
                    val points = session.predict(image.asAndroidBitmap(), box, originalCoordinates = false)
                    GnmMesh(session.crop(), points, SystemClock.elapsedRealtime() - start, session.cropToImage)
                }
            }
        }
}
