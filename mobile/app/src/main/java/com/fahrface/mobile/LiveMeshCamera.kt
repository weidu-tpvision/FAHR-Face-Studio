package com.fahrface.mobile

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.SystemClock
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.core.view.doOnLayout
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import java.io.Closeable
import java.util.concurrent.Executors

/** Single analysis thread. Coordinates are normalized to the mirrored preview. */
internal class LiveMeshTracker(context: Context) : Closeable {
    private val input = OnDeviceAiEngine.YuNetInput()
    private val session = GnmLandmarks.Session(context)
    private var previous: FloatArray? = null

    init { OnDeviceAiEngine.ensureYuNet(context) }

    fun analyze(frame: Bitmap): FloatArray? {
        val box = OnDeviceAiEngine.liveFaceBox(frame, input)
        if (box == null || minOf(box[2], box[3]) < 32) {
            previous = null
            return null
        }
        val points = session.predict(frame, box, originalCoordinates = true)
        val old = previous
        for (i in points.indices step 2) {
            var x = 1f - (points[i] + 0.5f) / frame.width
            var y = (points[i+1] + 0.5f) / frame.height
            // Reduce small frame-to-frame jitter without dragging across large movements.
            if (old != null) {
                val dx = x - old[i]
                val dy = y - old[i+1]
                val keep = (0.55f - 18f * (kotlin.math.abs(dx) + kotlin.math.abs(dy))).coerceAtLeast(0f)
                x -= dx * keep
                y -= dy * keep
            }
            points[i] = x
            points[i+1] = y
        }
        previous = points
        return points
    }

    override fun close() = session.close()
}

@Composable
internal fun LiveMeshCamera(
    opacity: Float, onStop: () -> Unit, driver: FaceMotionTracker? = null,
    onMotion: (FaceMotion?) -> Unit = {}
) {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val orientation = LocalConfiguration.current.orientation
    val view = remember(context) {
        PreviewView(context).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
    }
    var points by remember { mutableStateOf<FloatArray?>(null) }
    var status by remember { mutableStateOf("Starting front camera…") }
    val dot = remember {
        android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            strokeCap = android.graphics.Paint.Cap.ROUND
        }
    }
    val motionCallback by rememberUpdatedState(onMotion)
    val previewSize = if (driver == null) Modifier.fillMaxWidth() else Modifier.width(104.dp)
    val preview: @Composable () -> Unit = {
        Box(previewSize.aspectRatio(1f).clip(RoundedCornerShape(18.dp)).background(Color.Black)) {
            AndroidView(factory = { view }, modifier = Modifier.fillMaxSize())
            Canvas(Modifier.matchParentSize()) {
                if (opacity == 0f) return@Canvas
                val coordinates = points ?: return@Canvas
                drawIntoCanvas { canvas ->
                    val native = canvas.nativeCanvas
                    native.save()
                    native.scale(size.width, size.height)
                    dot.color = android.graphics.Color.rgb(8, 47, 73)
                    dot.alpha = (opacity * 255).toInt()
                    dot.strokeWidth = 0.008f
                    native.drawPoints(coordinates, dot)
                    dot.color = android.graphics.Color.rgb(103, 232, 249)
                    dot.alpha = (opacity * 255).toInt()
                    dot.strokeWidth = 0.0055f
                    native.drawPoints(coordinates, dot)
                    native.restore()
                }
            }
        }
    }
    if (driver == null) {
        preview()
        Text(status, fontSize = 14.sp, color = Color(0xFF67E8F9))
        Text("Front camera · One face · On device only · No recording", fontSize = 12.sp)
    } else {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(14.dp),
            verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
            preview()
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(status, fontSize = 14.sp, color = Color(0xFF67E8F9))
                Text("Face forward and relax your expression to recenter.", fontSize = 13.sp)
                Text("On device only · No recording", fontSize = 12.sp)
            }
        }
    }

    DisposableEffect(owner, view, orientation, driver) {
        val main = ContextCompat.getMainExecutor(context)
        val worker = Executors.newSingleThreadExecutor()
        val future = ProcessCameraProvider.getInstance(context)
        var provider: ProcessCameraProvider? = null
        var tracker: LiveMeshTracker? = null
        var closed = false
        val preview = Preview.Builder().build()
        val analysis = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        fun release() {
            if (closed) return
            closed = true
            analysis.clearAnalyzer()
            provider?.unbind(preview, analysis)
            worker.execute { tracker?.close() }
            worker.shutdown()
        }
        fun fail(error: Throwable) {
            if (closed) return
            release()
            points = null
            motionCallback(null)
            status = "Camera tracking unavailable. " + (error.message ?: "Check camera access.")
        }
        val lifecycle = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_PAUSE) {
                release()
                onStop()
            }
        }
        owner.lifecycle.addObserver(lifecycle)
        var lastFrame = 0L
        future.addListener({
            if (closed) return@addListener
            view.doOnLayout {
                if (closed) return@doOnLayout
                try {
                    val camera = future.get()
                    provider = camera
                    val rotation = view.display.rotation
                    preview.targetRotation = rotation
                    analysis.targetRotation = rotation
                    preview.setSurfaceProvider(view.surfaceProvider)
                    // Shared CameraX viewport ensures the same sensor crop for both streams.
                    val group = UseCaseGroup.Builder().addUseCase(preview).addUseCase(analysis)
                        .setViewPort(checkNotNull(view.viewPort)).build()
                    analysis.setAnalyzer(worker) { image ->
                        try {
                            val engine = tracker ?: LiveMeshTracker(context.applicationContext).also { tracker = it }
                            val rect = image.cropRect
                            val rotationMatrix = Matrix().apply {
                                postRotate(image.imageInfo.rotationDegrees.toFloat())
                            }
                            val source = image.toBitmap()
                            val upright = Bitmap.createBitmap(source, rect.left, rect.top,
                                rect.width(), rect.height(), rotationMatrix, false)
                            val result = engine.analyze(upright)
                            if (upright !== source) upright.recycle()
                            source.recycle()
                            val motion = driver?.track(result)
                            val now = SystemClock.elapsedRealtime()
                            val elapsed = now - lastFrame
                            lastFrame = now
                            main.execute {
                                if (!closed) {
                                    if (driver == null) points = result else motionCallback(motion)
                                    status = if (result == null) "Looking for a face…"
                                    else "729 landmarks · " + (if (elapsed in 1..10000)
                                        "%.1f fps".format(1000f / elapsed) else "Tracking")
                                }
                            }
                        } catch (e: Exception) {
                            main.execute { fail(e) }
                        } catch (e: LinkageError) {
                            main.execute { fail(e) }
                        } finally {
                            image.close()
                        }
                    }
                    camera.bindToLifecycle(owner, CameraSelector.DEFAULT_FRONT_CAMERA, group)
                } catch (e: Exception) {
                    fail(e)
                }
            }
        }, main)
        onDispose {
            owner.lifecycle.removeObserver(lifecycle)
            release()
        }
    }
}
