package com.fahrface.mobile

import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.*
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.*
import kotlin.math.*

@Composable
internal fun ExpandButton(expanded: Boolean, toggle: () -> Unit) {
    IconButton(onClick = toggle) {
        StudioIcon(if (expanded) Glyph.Restore else Glyph.Expand, TextSecondary, 20,
            if (expanded) "Restore view" else "Expand view")
    }
}

@Composable
internal fun AnalyzeStudio(
    analysisResult: AnalyzeResult?, selectedFaceIdx: Int,
    showLandmarks: Boolean, onLandmarks: (Boolean) -> Unit,
    age: String, onAge: (String) -> Unit,
    camera: () -> Unit, gallery: () -> Unit, expanded: Boolean, toggle: () -> Unit
) {
    val face = analysisResult?.faces?.getOrNull(selectedFaceIdx)
    StudioTitle("Portrait") {
        Text("Landmarks", fontSize = 14.sp, color = TextSecondary)
        Checkbox(showLandmarks, onLandmarks, Modifier.semantics { contentDescription = "Show landmarks" })
        ExpandButton(expanded, toggle)
    }
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp)).background(SurfaceSlate)) {
        Box(Modifier.fillMaxWidth().aspectRatio(if (expanded) 1f else 1.18f).background(Color(0xFF060C15)),
            contentAlignment = Alignment.Center) {
            val bmp = analysisResult?.originalBitmap
            if (bmp != null) {
                Canvas(Modifier.fillMaxSize().semantics { contentDescription = "Portrait with detected faces" }) {
                    val scale = min(
                        size.width / analysisResult.imageWidth.toFloat(),
                        size.height / analysisResult.imageHeight.toFloat()
                    )
                    val drawW = analysisResult.imageWidth * scale
                    val drawH = analysisResult.imageHeight * scale
                    val offX = (size.width - drawW) / 2f
                    val offY = (size.height - drawH) / 2f

                    drawImage(
                        image = bmp,
                        dstOffset = IntOffset(offX.roundToInt(), offY.roundToInt()),
                        dstSize = IntSize(drawW.roundToInt(), drawH.roundToInt())
                    )

                    analysisResult.faces.forEachIndexed { idx, f ->
                        val isSel = idx == selectedFaceIdx
                        val bx = offX + f.bbox[0] * scale
                        val by = offY + f.bbox[1] * scale
                        val bw = f.bbox[2] * scale
                        val bh = f.bbox[3] * scale

                        drawRect(
                            color = if (isSel) SkyAccent else Color.LightGray,
                            topLeft = Offset(bx, by),
                            size = Size(bw, bh),
                            style = Stroke(width = if (isSel) 6f else 3f)
                        )

                        if (showLandmarks && f.landmarks != null) {
                            val lm = f.landmarks
                            val re = Offset(offX + lm.rightEye.first * scale, offY + lm.rightEye.second * scale)
                            val le = Offset(offX + lm.leftEye.first * scale, offY + lm.leftEye.second * scale)
                            val nose = Offset(offX + lm.nose.first * scale, offY + lm.nose.second * scale)
                            val rm = Offset(offX + lm.rightMouth.first * scale, offY + lm.rightMouth.second * scale)
                            val lmPt = Offset(offX + lm.leftMouth.first * scale, offY + lm.leftMouth.second * scale)

                            drawLine(color = SkyAccent, start = re, end = le, strokeWidth = 3.5f)
                            drawCircle(color = SkyAccent, radius = 6f, center = re)
                            drawCircle(color = SkyAccent, radius = 6f, center = le)
                            drawCircle(color = AmberWarn, radius = 6f, center = nose)
                            drawCircle(color = Color(0xFFF472B6), radius = 6f, center = rm)
                            drawCircle(color = Color(0xFFF472B6), radius = 6f, center = lmPt)
                        }
                    }
                }
            } else Hint("Choose a portrait or try the sample")
        }
        Row(Modifier.fillMaxWidth().padding(12.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Button(onClick = gallery, modifier = Modifier.weight(1f).heightIn(min = 48.dp),
                shape = RoundedCornerShape(13.dp), contentPadding = PaddingValues(8.dp)) {
                StudioIcon(Glyph.Gallery, size = 19)
                Spacer(Modifier.width(8.dp))
                Text("Gallery")
            }
            Button(onClick = camera, modifier = Modifier.weight(1f).heightIn(min = 48.dp),
                shape = RoundedCornerShape(13.dp), contentPadding = PaddingValues(8.dp),
                colors = ButtonDefaults.buttonColors(containerColor = CardSlate, contentColor = TextPrimary)) {
                StudioIcon(Glyph.Camera, size = 19)
                Spacer(Modifier.width(8.dp))
                Text("Camera")
            }
        }
    }
    if (face == null) return
    StudioCard {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text("Estimated FaceAge", fontWeight = FontWeight.Medium, fontSize = 15.sp)
                Row(verticalAlignment = Alignment.Bottom) {
                    Text("%.1f".format(face.predictedAge), fontSize = 43.sp, lineHeight = 50.sp,
                        fontWeight = FontWeight.SemiBold, color = SkyAccent)
                    Text(" years", Modifier.padding(bottom = 6.dp), fontSize = 14.sp, color = TextSecondary)
                }
            }
            OutlinedTextField(value = age, onValueChange = onAge, modifier = Modifier.width(122.dp),
                label = { Text("Actual age", fontSize = 14.sp) }, placeholder = { Text("Optional", fontSize = 14.sp) },
                shape = RoundedCornerShape(13.dp), singleLine = true,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number, imeAction = ImeAction.Done))
        }
        val actual = age.toIntOrNull()
        if (actual != null) {
            val gap = (face.predictedAge - actual).let { if (abs(it) < .05f) 0f else it }
            Row(Modifier.fillMaxWidth().padding(top = 12.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("Age difference", fontSize = 14.sp)
                Text((if (gap > 0) "+" else "") + "%.1f yrs".format(gap), fontWeight = FontWeight.SemiBold)
            }
            Canvas(Modifier.fillMaxWidth().padding(horizontal = 6.dp, vertical = 7.dp).height(14.dp)) {
                drawLine(Brush.horizontalGradient(listOf(Color(0xFF289FBD), Color(0xFF526079), AmberWarn)),
                    Offset(0f, center.y), Offset(size.width, center.y), strokeWidth = 6.dp.toPx(), cap = StrokeCap.Round)
                val point = Offset(size.width * (.5f + gap.coerceIn(-15f, 15f) / 30), center.y)
                drawCircle(TextPrimary, 6.dp.toPx(), point)
                drawCircle(SurfaceSlate, 3.dp.toPx(), point)
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Hint("−15 years")
                Hint("0")
                Hint("+15 years")
            }
        } else Hint("Enter an age from 1 to 120 to compare.")
        ResearchDetails {
            Hint("${face.detectorBackend} · %.1f%% confidence".format(face.confidence * 100))
            Hint("Tilt %.2f° · Eye distance ${face.interocularPx ?: "—"} px".format(face.alignmentAngleDeg))
            Hint("FaceAge · %.1f ms · ${face.device}".format(face.inferenceMs))
            Hint("FaceAge is a model estimate for research use only.")
        }
    }
}

@Composable
internal fun ExplainStudio(face: FaceAnalysis?, opacity: Float, onOpacity: (Float) -> Unit,
    grid: Boolean, onGrid: (Boolean) -> Unit, expanded: Boolean, toggle: () -> Unit) {
    StudioTitle("Attention map") {
        Text("7 × 7 grid", color = TextSecondary, fontSize = 14.sp)
        Checkbox(grid, onGrid, Modifier.semantics { contentDescription = "Show patch grid" })
        ExpandButton(expanded, toggle)
    }
    if (face?.alignedBitmap == null) {
        Hint("Choose a portrait in Analyze to see the attention map.")
        return
    }
    Box(Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp)).background(Color(0xFF060C15)),
        contentAlignment = Alignment.Center) {
        Box(Modifier.fillMaxWidth(if (expanded) 1f else .73f).aspectRatio(1f)) {
            Image(face.alignedBitmap, "Aligned portrait", Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
            face.heatmapBitmap?.let {
                Image(it, "Attention heatmap", Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds, alpha = opacity)
            }
            if (grid) Canvas(Modifier.matchParentSize()) {
                for (i in 1..6) {
                    val pos = i * size.width / 7
                    val line = Color.White.copy(alpha = .4f)
                    drawLine(line, Offset(pos, 0f), Offset(pos, size.height), 1.dp.toPx())
                    drawLine(line, Offset(0f, pos), Offset(size.width, pos), 1.dp.toPx())
                }
            }
        }
    }
    StudioCard {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("Heatmap opacity", fontSize = 15.sp)
            Text("${(opacity * 100).roundToInt()}%", color = SkyAccent)
        }
        Slider(opacity, onOpacity, Modifier.semantics { contentDescription = "Heatmap opacity" })
        Hint("Warmer colors indicate higher attention.")
        HorizontalDivider(Modifier.padding(vertical = 8.dp), color = BorderSubtle)
        Text("Regional attention", fontWeight = FontWeight.SemiBold)
        face.regionalAttribution.forEach { (region, share) ->
            Row(Modifier.fillMaxWidth().padding(top = 7.dp, bottom = 4.dp)) {
                Text(region, Modifier.weight(1f), fontSize = 14.sp)
                Text("%.1f%%".format(share), fontSize = 14.sp, color = SkyAccent)
            }
            LinearProgressIndicator(progress = { share / 100f }, modifier = Modifier.fillMaxWidth().height(5.dp),
                color = SkyAccent, trackColor = BorderSubtle)
        }
        ResearchDetails {
            Hint("ViT attention rollout combines 12 layers and 12 heads across the 112 × 112 aligned portrait. Each patch covers 16 × 16 pixels.")
        }
    }
}

@Composable
internal fun ReconstructStudio(result: MaeResult?, loading: Boolean, ready: Boolean,
    reroll: () -> Unit, expanded: Boolean, toggle: () -> Unit) {
    StudioTitle("Reconstruction") { ExpandButton(expanded, toggle) }
    if (result != null) {
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Tile("Original", result.origBitmap)
            Tile("Masked input", result.maskedBitmap)
        }
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Tile("Reconstructed", result.compositeBitmap)
            Tile("Raw prediction", result.fullBitmap)
        }
    } else if (loading) {
        LinearProgressIndicator(Modifier.fillMaxWidth())
        Hint("Reconstructing masked patches…")
    } else if (!ready) {
        Hint("Choose a portrait in Analyze to start reconstruction.")
        return
    }
    StudioCard {
        if (result != null) {
            Text("${(result.maskRatio * 100).roundToInt()}% masked", fontSize = 20.sp, fontWeight = FontWeight.SemiBold)
            Hint("The model fills in ${result.numMasked} of ${result.totalPatches} patches using the visible pixels.")
        }
        Button(onClick = reroll, enabled = !loading && ready,
            modifier = Modifier.fillMaxWidth().padding(top = 12.dp).heightIn(min = 48.dp),
            shape = RoundedCornerShape(13.dp)) { Text("New random mask") }
        if (result != null) ResearchDetails {
            Hint("Pixel MSE Loss · %.4f".format(result.loss))
            Hint("MAE latency · %.1f ms".format(result.inferenceMs))
            Hint("FAHR-Face MAE · WebFace42M. The reconstruction keeps the visible patches. The raw prediction shows every decoded patch.")
        }
    }
}

@Composable
private fun RowScope.Tile(label: String, bitmap: ImageBitmap?) {
    Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
        if (bitmap != null) Image(bitmap, label, Modifier.fillMaxWidth().aspectRatio(1f).clip(RoundedCornerShape(16.dp)))
        Text(label, Modifier.padding(top = 5.dp), color = TextSecondary, fontSize = 14.sp)
    }
}
