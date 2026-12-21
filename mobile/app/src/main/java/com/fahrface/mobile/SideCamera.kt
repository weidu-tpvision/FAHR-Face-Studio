package com.fahrface.mobile

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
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
import kotlinx.coroutines.delay

@Composable
internal fun SideCamera(left: Boolean, busy: Boolean, error: String?, cancel: () -> Unit,
                        retry: () -> Unit, accept: (Bitmap) -> Unit) {
    val side = if (left) "left" else "right"
    var shot by remember { mutableStateOf<Bitmap?>(null) }
    var failure by remember { mutableStateOf<String?>(null) }
    var countdown by remember { mutableIntStateOf(-1) }
    var shutter by remember { mutableStateOf<(() -> Unit)?>(null) }
    val owner = LocalLifecycleOwner.current
    DisposableEffect(owner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_PAUSE && shot == null) cancel()
        }
        owner.lifecycle.addObserver(observer)
        onDispose { owner.lifecycle.removeObserver(observer) }
    }
    LaunchedEffect(countdown) {
        if (countdown > 0) {
            delay(1000)
            countdown--
        } else if (countdown == 0) shutter?.invoke()
    }
    val photo = shot
    AlertDialog(onDismissRequest = cancel,
        title = { Text(if (photo == null) "Turn to your $side" else "Review $side photo") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                if (photo != null) {
                    Image(photo.asImageBitmap(), "Captured $side photo", Modifier.fillMaxWidth().aspectRatio(1f))
                    Text("Check that both eyes and your chin are visible.")
                    TextButton(onClick = { retry(); shot = null; countdown = -1 }, enabled = !busy) {
                        Text("Retake")
                    }
                } else if (failure == null) {
                    Text("Center your face, then turn 30–45° to your $side. Keep the same expression and hold still.")
                    Box(Modifier.fillMaxWidth().aspectRatio(1f).background(Color.Black), contentAlignment = Alignment.Center) {
                        SidePreview(
                            ready = { shutter = it },
                            failed = { failure = it; countdown = -1 },
                            captured = { shot = it }
                        )
                        Canvas(Modifier.fillMaxSize()) {
                            drawOval(Color.White, Offset(size.width*.19f, size.height*.09f),
                                Size(size.width*.62f, size.height*.82f), style = Stroke(2.dp.toPx()))
                        }
                        Text(if (left) "←" else "→", color = Color.Cyan, fontSize = 34.sp,
                            modifier = Modifier.align(if (left) Alignment.CenterStart else Alignment.CenterEnd)
                                .background(Color.Black.copy(alpha = .55f)).padding(4.dp))
                        if (countdown > 0) Text("$countdown", fontSize = 42.sp, color = Color.White,
                            modifier = Modifier.background(Color.Black.copy(alpha = .6f)).padding(8.dp))
                    }
                    Text("Mirrored preview · Photo saved unmirrored", fontSize = 12.sp)
                }
                (failure ?: error)?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                if (busy) LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        },
        confirmButton = {
            if (photo != null) Button(onClick = { accept(photo) }, enabled = !busy) { Text("Use photo") }
            else if (failure == null) Button(onClick = { countdown = 3 },
                enabled = shutter != null && countdown < 0) {
                Text(when {
                    shutter == null -> "Starting…"
                    countdown < 0 -> "Capture in 3s"
                    else -> "Hold still…"
                })
            }
        },
        dismissButton = { TextButton(onClick = cancel) { Text("Cancel") } })
}

@Composable
private fun SidePreview(ready: ((() -> Unit)?) -> Unit, failed: (String) -> Unit, captured: (Bitmap) -> Unit) {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val orientation = LocalConfiguration.current.orientation
    val view = remember(context) {
        PreviewView(context).apply { implementationMode = PreviewView.ImplementationMode.COMPATIBLE }
    }
    AndroidView(factory = { view }, modifier = Modifier.fillMaxSize())
    DisposableEffect(view, owner, orientation) {
        val main = ContextCompat.getMainExecutor(context)
        val future = ProcessCameraProvider.getInstance(context)
        val preview = Preview.Builder().build()
        val capture = ImageCapture.Builder().setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY).build()
        var provider: ProcessCameraProvider? = null
        var closed = false
        fun fail() {
            if (!closed) failed("Front camera unavailable. Cancel to choose a photo instead.")
        }
        val callback = object : ImageCapture.OnImageCapturedCallback() {
            override fun onError(exception: ImageCaptureException) = fail()
            override fun onCaptureSuccess(image: ImageProxy) {
                try {
                    if (closed) return
                    val rect = image.cropRect
                    val rotate = Matrix().apply { setRotate(image.imageInfo.rotationDegrees.toFloat()) }
                    val source = image.toBitmap()
                    val photo = Bitmap.createBitmap(source, rect.left, rect.top, rect.width(), rect.height(), rotate, true)
                    if (source !== photo) source.recycle()
                    captured(photo)
                } catch (_: Exception) {
                    fail()
                } finally {
                    image.close()
                }
            }
        }
        future.addListener({
            if (closed) return@addListener
            view.doOnLayout {
                if (closed) return@doOnLayout
                try {
                    val camera = future.get()
                    provider = camera
                    preview.targetRotation = view.display.rotation
                    capture.targetRotation = preview.targetRotation
                    preview.setSurfaceProvider(view.surfaceProvider)
                    val group = UseCaseGroup.Builder().addUseCase(preview).addUseCase(capture)
                        .setViewPort(checkNotNull(view.viewPort)).build()
                    camera.bindToLifecycle(owner, CameraSelector.DEFAULT_FRONT_CAMERA, group)
                    ready { if (!closed) capture.takePicture(main, callback) }
                } catch (_: Exception) {
                    fail()
                }
            }
        }, main)
        onDispose {
            closed = true
            ready(null)
            provider?.unbind(preview, capture)
        }
    }
}
