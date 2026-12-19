package com.fahrface.mobile

import android.opengl.GLSurfaceView
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.LifecycleResumeEffect
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

@OptIn(ExperimentalFoundationApi::class)
@Composable
internal fun HeadViewer(head: FittedHead, animating: Boolean, samples: IntArray?, expanded: Boolean, stop: () -> Unit) {
    val context = LocalContext.current
    val neutral = remember(head) { head.neutral() }
    val renderer = remember(head) { HeadRenderer(head, neutral) }
    val surface = remember(renderer) {
        GLSurfaceView(context).apply {
            setRenderer(renderer)
            renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
        }
    }
    LifecycleResumeEffect(surface) {
        surface.onResume()
        onPauseOrDispose { surface.onPause() }
    }
    var attention by remember(head) { mutableStateOf(false) }
    var opacity by remember(head) { mutableFloatStateOf(.7f) }
    val available = remember(samples) { samples?.any { it != 0 } == true }
    val overlay = remember(samples, attention, opacity) {
        if (attention && available && samples != null && opacity > 0) Overlay(samples, opacity) else null
    }
    var wire by remember(head) { mutableStateOf(false) }
    var editing by remember(head) { mutableStateOf(false) }
    var weights by remember(head) { mutableStateOf(renderer.weights) }
    val driver = remember(head, animating) { if (animating) FaceMotionTracker(neutral) else null }
    var motion by remember(driver) { mutableStateOf<FaceMotion?>(null) }
    val resting = remember { FaceMotion(0f, 0f, 0f, FloatArray(expressionNames.size)) }
    val active = if (animating) motion ?: resting else null
    SideEffect {
        if (renderer.motion !== active || renderer.overlay !== overlay) {
            renderer.overlay = overlay
            renderer.motion = active
            surface.requestRender()
        }
    }
    fun update(next: FloatArray) {
        weights = next
        renderer.weights = next
        surface.requestRender()
    }
    val editor = remember { BringIntoViewRequester() }
    LaunchedEffect(editing, animating) {
        if (editing && !animating) editor.bringIntoView()
    }
    Column(Modifier.fillMaxWidth().bringIntoViewRequester(editor), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
            Box(Modifier.widthIn(max = when {
                animating -> 264.dp
                editing -> 212.dp
                expanded -> Dp.Infinity
                else -> 342.dp
            })
                .fillMaxWidth().aspectRatio(1f)
                .semantics { contentDescription = "Interactive 3D head" }
                .pointerInput(surface, animating) {
                    if (animating) return@pointerInput
                    detectTransformGestures { _, pan, zoom, _ ->
                        renderer.yaw += pan.x * 180f / size.width
                        renderer.pitch = (renderer.pitch + pan.y * 180f / size.height).coerceIn(-85f,85f)
                        renderer.zoom = (renderer.zoom * zoom).coerceIn(0.65f, 4f)
                        surface.requestRender()
                    }
                }) {
                key(surface) { AndroidView(factory = { surface }, modifier = Modifier.fillMaxSize()) }
            }
        }
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text("Wireframe", fontSize = 14.sp)
            Spacer(Modifier.width(10.dp))
            Switch(checked = wire, onCheckedChange = {
                wire = it
                renderer.wire = it
                surface.requestRender()
            })
            Spacer(Modifier.weight(1f))
            if (driver != null) {
                TextButton(onClick = { driver.recenter() }) { Text("Recenter pose") }
                TextButton(onClick = stop) { Text("Stop") }
            } else {
                TextButton(onClick = { editing = !editing }) { Text(if (editing) "Done" else "Expressions") }
                TextButton(onClick = {
                    renderer.yaw = 0f
                    renderer.pitch = 0f
                    renderer.zoom = 1f
                    surface.requestRender()
                }) { Text("Reset view") }
            }
        }
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            FilterChip(selected = attention, onClick = { attention = !attention }, enabled = available,
                label = { Text("3D FAHR attention") })
            if (attention) {
                Slider(opacity, { opacity = it },
                    Modifier.weight(1f).semantics { contentDescription = "Attention opacity" })
                Text("${(opacity * 100).roundToInt()}%", fontSize = 13.sp)
            }
        }
        if (attention && !editing) {
            Text("Photo only · Warmer colors indicate higher attention. Gray areas are unmapped.",
                color = Color(0xFF94A3B8), fontSize = 12.sp)
        } else if (samples != null && !available) {
            Text("No visible face surface in the attention crop.", fontSize = 12.sp)
        }
        if (driver != null) {
            LiveMeshCamera(0f, stop, driver) { motion = it }
        } else if (editing) {
            Column {
                expressionNames.forEachIndexed { index, label ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(label, Modifier.width(88.dp), fontSize = 14.sp)
                        Slider(weights[index], { value -> update(weights.copyOf().apply { this[index] = value }) },
                            Modifier.weight(1f).semantics { contentDescription = label })
                        Text("${(weights[index] * 100).roundToInt()}%", Modifier.width(46.dp),
                            fontSize = 14.sp, textAlign = TextAlign.End)
                    }
                }
                TextButton(onClick = { update(FloatArray(weights.size)) }) { Text("Reset expressions") }
            }
        }
    }
    MeshExportButtons(if (animating) neutral else head, active?.weights ?: weights)
    if (!animating) Text("Drag to rotate · Pinch to zoom", color = Color(0xFF67E8F9), fontSize = 14.sp)
    Text("17,821 vertices · 35,324 triangles · Offline", fontSize = 12.sp)
    Text("Estimated from one photo. Depth and hidden features are inferred.",
        color = Color(0xFF94A3B8), fontSize = 12.sp)
}

private fun direct(bytes: Int) = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder())

private class Overlay(val colors: IntArray, val opacity: Float)

private class HeadRenderer(private val head: FittedHead, private val neutral: FittedHead) : GLSurfaceView.Renderer {
    @Volatile var yaw = 0f
    @Volatile var pitch = 0f
    @Volatile var zoom = 1f
    @Volatile var wire = false

    private val positions = direct(head.vertices.size * 4).asFloatBuffer()
    private val normals = direct(head.vertices.size * 4).asFloatBuffer()
    private val triangles = direct(head.triangles.size * 2).asShortBuffer()
    private val edges = direct(head.triangles.size * 4).asShortBuffer()

    @Volatile var overlay: Overlay? = null
    private var uploaded: Overlay? = null
    private val colors = direct(head.vertices.size / 3 * 4)

    @Volatile var motion: FaceMotion? = null
    @Volatile var weights = FloatArray(expressionNames.size)
    private var rendered: FloatArray? = null

    init {
        val t = head.triangles
        triangles.put(t).rewind()
        for (i in t.indices step 3) {
            for (j in 0..2) edges.put(t[i+j]).put(t[i+(j+1)%3])
        }
        edges.rewind()
    }

    private fun updateMesh(frame: FaceMotion?) {
        val current = frame?.weights ?: weights
        if (rendered === current) return
        val p = (if (frame == null) head else neutral).blend(current)
        positions.put(p).rewind()
        normals.put(vertexNormals(p, head.triangles)).rewind()
        rendered = current
    }

    // A second pass preserves the shaded base and leaves unmapped vertices transparent.
    private fun drawAttention(gl: GL10, layer: Overlay) = with(gl) {
        if (uploaded !== layer) {
            colors.clear()
            for (rgb in layer.colors) {
                val alpha = if (rgb == 0) 0f else layer.opacity
                for (shift in 16 downTo 0 step 8) {
                    colors.put((((rgb ushr shift) and 255) * alpha).roundToInt().toByte())
                }
                colors.put((255 * alpha).roundToInt().toByte())
            }
            colors.rewind()
            uploaded = layer
        }
        glDisable(GL10.GL_LIGHTING)
        glEnableClientState(GL10.GL_COLOR_ARRAY)
        glColorPointer(4, GL10.GL_UNSIGNED_BYTE, 0, colors)
        glDepthFunc(GL10.GL_EQUAL)
        glEnable(GL10.GL_BLEND)
        glBlendFunc(GL10.GL_ONE, GL10.GL_ONE_MINUS_SRC_ALPHA)
        glDrawElements(GL10.GL_TRIANGLES, triangles.capacity(), GL10.GL_UNSIGNED_SHORT, triangles)
        glDisable(GL10.GL_BLEND)
        glDepthFunc(GL10.GL_LESS)
        glDisableClientState(GL10.GL_COLOR_ARRAY)
    }

    override fun onSurfaceCreated(gl: GL10, config: EGLConfig) = with(gl) {
        glClearColor(0.025f, 0.045f, 0.09f, 1f)
        glEnable(GL10.GL_DEPTH_TEST)
        glEnableClientState(GL10.GL_VERTEX_ARRAY)
        glEnableClientState(GL10.GL_NORMAL_ARRAY)
        glVertexPointer(3, GL10.GL_FLOAT, 0, positions)
        glNormalPointer(GL10.GL_FLOAT, 0, normals)
        glEnable(GL10.GL_LIGHT0)
        glLightfv(GL10.GL_LIGHT0, GL10.GL_POSITION, floatArrayOf(-0.45f,0.65f,1f,0f),0)
        glLightfv(GL10.GL_LIGHT0, GL10.GL_AMBIENT, floatArrayOf(.20f,.23f,.27f,1f),0)
        glLightfv(GL10.GL_LIGHT0, GL10.GL_DIFFUSE, floatArrayOf(.78f,.78f,.78f,1f),0)
        glMaterialfv(GL10.GL_FRONT_AND_BACK, GL10.GL_AMBIENT_AND_DIFFUSE,
            floatArrayOf(.65f,.73f,.84f,1f),0)
    }

    override fun onSurfaceChanged(gl: GL10, width: Int, height: Int) {
        gl.glViewport(0,0,width,height)
    }

    override fun onDrawFrame(gl: GL10) = with(gl) {
        val frame = motion
        updateMesh(frame)
        glClear(GL10.GL_COLOR_BUFFER_BIT or GL10.GL_DEPTH_BUFFER_BIT)
        glMatrixMode(GL10.GL_PROJECTION)
        glLoadIdentity()
        val radius = if (frame == null) .195f / zoom else .21f
        glOrthof(-radius, radius, -radius, radius, -1f, 1f)
        glMatrixMode(GL10.GL_MODELVIEW)
        glLoadIdentity()
        if (frame == null) {
            glRotatef(pitch, 1f,0f,0f)
            glRotatef(yaw, 0f,1f,0f)
        } else {
            // Mirror the driven mesh, including asymmetric winks, like the front preview.
            glScalef(-1f, 1f, 1f)
            glRotatef(-frame.roll, 0f,0f,1f)
            glRotatef(frame.pitch, 1f,0f,0f)
            glRotatef(-frame.yaw, 0f,1f,0f)
        }
        glTranslatef(0f,-.235f,-.035f)
        val showLines = wire
        if (showLines) {
            glDisable(GL10.GL_LIGHTING)
            glColor4f(.03f,.07f,.13f,1f)
            glEnable(GL10.GL_POLYGON_OFFSET_FILL)
            glPolygonOffset(1f,1f)
        } else glEnable(GL10.GL_LIGHTING)
        glDrawElements(GL10.GL_TRIANGLES, triangles.capacity(), GL10.GL_UNSIGNED_SHORT, triangles)
        overlay?.let { drawAttention(gl, it) }
        if (showLines) {
            glDisable(GL10.GL_POLYGON_OFFSET_FILL)
            glColor4f(.32f,.85f,.95f,1f)
            glDrawElements(GL10.GL_LINES, edges.capacity(), GL10.GL_UNSIGNED_SHORT, edges)
        }
    }
}
