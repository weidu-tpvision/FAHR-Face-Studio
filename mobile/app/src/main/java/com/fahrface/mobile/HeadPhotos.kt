package com.fahrface.mobile

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.exifinterface.media.ExifInterface
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

internal data class SidePhotos(val left: PhotoView? = null, val right: PhotoView? = null) {
    val views = listOfNotNull(left, right)
}

private suspend fun readSide(context: Context, uri: Uri): PhotoView = withContext(Dispatchers.IO) {
    fun stream() = requireNotNull(context.contentResolver.openInputStream(uri)) { "Cannot read this photo." }
    val orientation = stream().use {
        ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
    }
    val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    stream().use { BitmapFactory.decodeStream(it, null, options) }
    options.inJustDecodeBounds = false
    while (maxOf(options.outWidth, options.outHeight) / options.inSampleSize.coerceAtLeast(1) > 2048) {
        options.inSampleSize = options.inSampleSize.coerceAtLeast(1) * 2
    }
    val raw = requireNotNull(stream().use { BitmapFactory.decodeStream(it, null, options) }) {
        "Could not decode the selected photo."
    }
    val bitmap = OnDeviceAiEngine.orient(raw, orientation)
    try {
        prepareSide(context, bitmap)
    } finally {
        bitmap.recycle()
    }
}

internal suspend fun prepareSide(context: Context, bitmap: Bitmap): PhotoView = withContext(Dispatchers.Default) {
    val box = OnDeviceAiEngine.singleFaceBox(context, bitmap)
    val mesh = GnmLandmarks.predict(context, bitmap.asImageBitmap(), box)
    // Keep a double-resolution crop, not another full camera frame.
    val transform = Matrix()
    check(mesh.cropToImage.invert(transform))
    transform.postScale(2f, 2f)
    val size = 2 * GnmLandmarks.SIZE
    val crop = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
    Canvas(crop).drawBitmap(bitmap, transform, Paint(Paint.FILTER_BITMAP_FLAG))
    PhotoView(mesh.points, Matrix().apply { setScale(2f, 2f) }, crop)
}

@Composable
internal fun HeadPhotos(front: ImageBitmap, current: SidePhotos, dismiss: () -> Unit,
                        apply: (SidePhotos) -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var draft by remember { mutableStateOf(current) }
    var pickingLeft by remember { mutableStateOf(true) }
    var busy by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf<String?>(null) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) scope.launch {
            busy = true
            error = null
            try {
                val view = readSide(context, uri)
                draft = if (pickingLeft) draft.copy(left = view) else draft.copy(right = view)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                error = e.message ?: "Could not load photo."
            } finally {
                busy = false
            }
        }
    }
    AlertDialog(onDismissRequest = dismiss, title = { Text("Head photos · ${1+draft.views.size}/3") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Use the same person, expression and lighting. Add either side or both, turning about 30–45°.")
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Image(front, "Front photo", Modifier.size(60.dp))
                    Text("Front · Analyze", Modifier.padding(start = 12.dp))
                }
                for (left in listOf(true, false)) {
                    val label = if (left) "left" else "right"
                    val view = if (left) draft.left else draft.right
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        if (view != null) Image(view.photo.asImageBitmap(), "$label photo", Modifier.size(60.dp))
                        OutlinedButton(enabled = !busy, onClick = {
                            pickingLeft = left
                            picker.launch("image/*")
                        }) { Text(if (view == null) "Add $label photo" else "Replace $label") }
                        if (view != null) TextButton(enabled = !busy, onClick = {
                            draft = if (left) draft.copy(left = null) else draft.copy(right = null)
                            error = null
                        }) { Text("Remove") }
                    }
                }
                if (busy) LinearProgressIndicator(Modifier.fillMaxWidth())
                error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
            }
        },
        confirmButton = {
            Button(onClick = { apply(draft) }, enabled = !busy) {
                Text(if (draft.views.isEmpty()) "Use front only" else "Use ${1+draft.views.size} photos")
            }
        },
        dismissButton = { TextButton(onClick = dismiss) { Text("Cancel") } })
}
