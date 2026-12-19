package com.fahrface.mobile

import android.content.Context
import android.content.Intent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.*

private class LocalDocument(format: MeshFormat) : ActivityResultContracts.CreateDocument(format.mime) {
    override fun createIntent(context: Context, input: String): Intent =
        super.createIntent(context, input).putExtra(Intent.EXTRA_LOCAL_ONLY, true)
}

@Composable
internal fun MeshExportButtons(head: FittedHead, weights: FloatArray) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var pending by remember { mutableStateOf<Pair<FittedHead, FloatArray>?>(null) }
    var saving by remember { mutableStateOf(false) }
    var message by remember(head, weights) { mutableStateOf("") }
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        for (format in MeshFormat.entries) {
            val picker = rememberLauncherForActivityResult(remember { LocalDocument(format) }) { uri ->
                val snapshot = pending
                pending = null
                if (uri == null || snapshot == null) return@rememberLauncherForActivityResult
                saving = true
                message = "Saving $format…"
                scope.launch {
                    try {
                        withContext(Dispatchers.IO) {
                            checkNotNull(context.contentResolver.openOutputStream(uri, "wt")).use {
                                format.write(snapshot.first, snapshot.second, it)
                            }
                        }
                        message = "$format saved"
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        message = "Could not save $format. Try another local folder."
                    } finally {
                        saving = false
                    }
                }
            }
            OutlinedButton(enabled = !saving, modifier = Modifier.weight(1f), onClick = {
                message = ""
                pending = head to weights
                picker.launch("fahr-head.${format.name.lowercase()}")
            }) { Text("Export $format") }
        }
    }
    if (message.isNotEmpty()) Text(message)
}
