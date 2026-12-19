package com.fahrface.mobile

import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.*
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.graphics.PathParser

internal val BgObsidian = Color(0xFF090F19)
internal val SurfaceSlate = Color(0xFF111B29)
internal val CardSlate = Color(0xFF192638)
internal val BorderSubtle = Color(0xFF29394C)
internal val SkyAccent = Color(0xFF61DDF6)
internal val EmeraldGood = Color(0xFF5ADDB6)
internal val AmberWarn = Color(0xFFFFBE70)
internal val TextPrimary = Color(0xFFEEF5FF)
internal val TextSecondary = Color(0xFFA4B5C9)

internal enum class Glyph(val path: String) {
    Face("M8 3H4v5m12-5h4v5M4 16v5h4m12-5v5h-4M9 10h.1m5.9 0h.1M9 15q3 3 6 0"),
    Bars("M3 19V9m6 10V4m6 15v-7m6 7V6"),
    Tiles("M3 3h7v7H3zM14 14h7v7h-7zM3 14h7v7H3zM14 6h7m-3.5-3.5v7"),
    Cube("M12 2L3 7v10l9 5 9-5V7zM3 7l9 5 9-5m-9 5v10"),
    Camera("M3 7h4l2-3h6l2 3h4v13H3zM16 13a4 4 0 1 1-8 0 4 4 0 0 1 8 0"),
    Gallery("M3 4h18v16H3zM3 17l6-6 4 4 3-3 5 5M16 8h.1"),
    Settings("M3 7h5m4 0h9M3 17h9m4 0h5M8 4h4v6H8zM12 14h4v6h-4z"),
    Open("M6 9l6 6 6-6"), Close("M6 15l6-6 6 6"),
    Expand("M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"),
    Restore("M3 8h5V3m8 0v5h5M3 16h5v5m8 0v-5h5")
}

@Composable
internal fun StudioIcon(glyph: Glyph, color: Color = LocalContentColor.current, size: Int = 22, label: String? = null) {
    val path = remember(glyph) { PathParser.createPathFromPathData(glyph.path).asComposePath() }
    Canvas(Modifier.size(size.dp).semantics { if (label != null) contentDescription = label }) {
        scale(this.size.width / 24f, pivot = androidx.compose.ui.geometry.Offset.Zero) {
            drawPath(path, color, style = Stroke(1.8f, cap = StrokeCap.Round, join = StrokeJoin.Round))
        }
    }
}

@Composable
internal fun StudioHeader(sample: () -> Unit, settings: () -> Unit) {
    Row(Modifier.fillMaxWidth().statusBarsPadding().padding(start = 16.dp, end = 6.dp)
        .heightIn(min = 56.dp), verticalAlignment = Alignment.CenterVertically) {
        StudioIcon(Glyph.Face, SkyAccent, 32)
        Spacer(Modifier.width(8.dp))
        Column(Modifier.weight(1f)) {
            Text("FAHR-Face Studio", fontSize = 18.sp, fontWeight = FontWeight.Bold)
            Text("On device", fontSize = 12.sp, color = EmeraldGood)
        }
        TextButton(onClick = sample) { Text("Sample") }
        IconButton(onClick = settings) { StudioIcon(Glyph.Settings, TextSecondary, label = "Settings") }
    }
}

private val workspaces = listOf("Analyze" to Glyph.Face, "Explain" to Glyph.Bars,
    "Reconstruct" to Glyph.Tiles, "3D Studio" to Glyph.Cube)

@Composable
internal fun StudioNavigation(selected: Int, onSelect: (Int) -> Unit) {
    Column(Modifier.background(SurfaceSlate).navigationBarsPadding()) {
        HorizontalDivider(color = BorderSubtle)
        Row(Modifier.fillMaxWidth().selectableGroup().padding(horizontal = 6.dp, vertical = 6.dp)) {
            workspaces.forEachIndexed { index, (title, icon) ->
                val active = index == selected
                val color = if (active) SkyAccent else TextSecondary
                Column(
                    Modifier.weight(1f).clip(RoundedCornerShape(14.dp))
                        .background(if (active) Color(0xFF143144) else Color.Transparent)
                        .selectable(active, role = Role.Tab) { onSelect(index) }
                        .padding(vertical = 7.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    StudioIcon(icon, color)
                    Spacer(Modifier.height(4.dp))
                    Text(title, fontSize = 12.sp, lineHeight = 16.sp, color = color, fontWeight = FontWeight.Medium)
                }
            }
        }
    }
}

@Composable
internal fun StudioCard(content: @Composable ColumnScope.() -> Unit) {
    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(20.dp), color = SurfaceSlate,
        border = BorderStroke(1.dp, BorderSubtle)) {
        Column(Modifier.padding(start = 16.dp, end = 16.dp, top = 14.dp, bottom = 6.dp), content = content)
    }
}

@Composable
internal fun StudioTitle(title: String, actions: @Composable RowScope.() -> Unit = {}) {
    Row(Modifier.fillMaxWidth().heightIn(min = 44.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(title, Modifier.weight(1f), fontSize = 19.sp, fontWeight = FontWeight.SemiBold)
        actions()
    }
}

@Composable
internal fun ResearchDetails(content: @Composable ColumnScope.() -> Unit) {
    var open by remember { mutableStateOf(false) }
    HorizontalDivider(Modifier.padding(top = 12.dp), color = BorderSubtle)
    Row(Modifier.fillMaxWidth().clickable { open = !open }.heightIn(min = 48.dp),
        verticalAlignment = Alignment.CenterVertically) {
        Text("Research details", Modifier.weight(1f), fontWeight = FontWeight.Medium, fontSize = 14.sp)
        StudioIcon(if (open) Glyph.Close else Glyph.Open, TextSecondary, 18,
            if (open) "Collapse" else "Expand")
    }
    if (open) Column(verticalArrangement = Arrangement.spacedBy(6.dp), content = content)
}

@Composable
internal fun Hint(text: String) {
    Text(text, color = TextSecondary, fontSize = 13.sp, lineHeight = 18.sp)
}

@Composable
internal fun DetectorSettings(current: String, dismiss: () -> Unit, select: (String) -> Unit) {
    var choice by remember { mutableStateOf(current) }
    AlertDialog(
        onDismissRequest = dismiss,
        containerColor = SurfaceSlate,
        title = { Text("Analysis settings") },
        text = {
            Column {
                Text("Face detector", color = TextPrimary, fontWeight = FontWeight.SemiBold)
                Column(Modifier.selectableGroup()) {
                    for ((key, label) in listOf("retinaface" to "RetinaFace · Reference", "yunet" to "YuNet · Fast")) {
                        Row(Modifier.fillMaxWidth().selectable(choice == key, role = Role.RadioButton) { choice = key }
                            .heightIn(min = 52.dp), verticalAlignment = Alignment.CenterVertically) {
                            RadioButton(selected = choice == key, onClick = null)
                            Spacer(Modifier.width(12.dp))
                            Text(label, color = TextPrimary)
                        }
                    }
                }
                Hint("Changing the detector reanalyzes the current photo and clears entered ages.")
                Spacer(Modifier.height(14.dp))
                Hint("All models run offline. Photos stay on this device.")
            }
        },
        confirmButton = { TextButton(onClick = { select(choice) }) { Text(if (choice == current) "Done" else "Apply") } },
        dismissButton = { TextButton(onClick = dismiss) { Text("Cancel") } }
    )
}
