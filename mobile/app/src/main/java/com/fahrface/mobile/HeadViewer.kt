package com.fahrface.mobile

import android.opengl.GLSurfaceView
import androidx.compose.foundation.gestures.detectTransformGestures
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
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.LifecycleResumeEffect
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.sqrt

@Composable
internal fun HeadViewer(head: FittedHead) {
    val context = LocalContext.current
    val renderer = remember(head) { HeadRenderer(head) }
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
    var wire by remember(head) { mutableStateOf(false) }
    Box(Modifier.fillMaxWidth().aspectRatio(1f)
        .semantics { contentDescription = "Interactive 3D head" }
        .pointerInput(surface) {
            detectTransformGestures { _, pan, zoom, _ ->
                renderer.yaw += pan.x * 180f / size.width
                renderer.pitch = (renderer.pitch + pan.y * 180f / size.height).coerceIn(-85f,85f)
                renderer.zoom = (renderer.zoom * zoom).coerceIn(0.65f, 4f)
                surface.requestRender()
            }
        }) {
        AndroidView(factory = { surface }, modifier = Modifier.fillMaxSize())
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
        TextButton(onClick = {
            renderer.yaw = 0f
            renderer.pitch = 0f
            renderer.zoom = 1f
            surface.requestRender()
        }) { Text("Reset view") }
    }
    Text("Drag to rotate · Pinch to zoom", color = Color(0xFF67E8F9), fontSize = 14.sp)
    Text("17,821 vertices · 35,324 triangles · Offline", fontSize = 12.sp)
    Text("Estimated from one photo. Depth and hidden features are inferred.",
        color = Color(0xFF94A3B8), fontSize = 12.sp)
}

private fun direct(bytes: Int) = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder())

private class HeadRenderer(private val head: FittedHead) : GLSurfaceView.Renderer {
    @Volatile var yaw = 0f
    @Volatile var pitch = 0f
    @Volatile var zoom = 1f
    @Volatile var wire = false

    private val positions = direct(head.vertices.size * 4).asFloatBuffer()
    private val normals = direct(head.vertices.size * 4).asFloatBuffer()
    private val triangles = direct(head.triangles.size * 2).asShortBuffer()
    private val edges = direct(head.triangles.size * 4).asShortBuffer()

    init {
        val p = head.vertices
        val t = head.triangles
        positions.put(p).rewind()
        triangles.put(t).rewind()
        // Area-weighted vertex normals preserve the silhouette and small facial details.
        val n = FloatArray(p.size)
        for (i in t.indices step 3) {
            val a = t[i]*3
            val b = t[i+1]*3
            val c = t[i+2]*3
            val ux = p[b]-p[a]; val uy = p[b+1]-p[a+1]; val uz = p[b+2]-p[a+2]
            val vx = p[c]-p[a]; val vy = p[c+1]-p[a+1]; val vz = p[c+2]-p[a+2]
            for (j in 0..2) {
                val k = 3*t[i+j]
                n[k] += uy*vz-uz*vy
                n[k+1] += uz*vx-ux*vz
                n[k+2] += ux*vy-uy*vx
                edges.put(t[i+j]).put(t[i+(j+1)%3])
            }
        }
        edges.rewind()
        for (i in n.indices step 3) {
            val len = sqrt(n[i]*n[i]+n[i+1]*n[i+1]+n[i+2]*n[i+2]).coerceAtLeast(1e-12f)
            normals.put(n[i]/len).put(n[i+1]/len).put(n[i+2]/len)
        }
        normals.rewind()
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
        glClear(GL10.GL_COLOR_BUFFER_BIT or GL10.GL_DEPTH_BUFFER_BIT)
        glMatrixMode(GL10.GL_PROJECTION)
        glLoadIdentity()
        val radius = .195f / zoom
        glOrthof(-radius, radius, -radius, radius, -1f, 1f)
        glMatrixMode(GL10.GL_MODELVIEW)
        glLoadIdentity()
        glRotatef(pitch, 1f,0f,0f)
        glRotatef(yaw, 0f,1f,0f)
        glTranslatef(0f,-.235f,-.035f)
        val showLines = wire
        if (showLines) {
            glDisable(GL10.GL_LIGHTING)
            glColor4f(.03f,.07f,.13f,1f)
            glEnable(GL10.GL_POLYGON_OFFSET_FILL)
            glPolygonOffset(1f,1f)
        } else glEnable(GL10.GL_LIGHTING)
        glDrawElements(GL10.GL_TRIANGLES, triangles.capacity(), GL10.GL_UNSIGNED_SHORT, triangles)
        if (showLines) {
            glDisable(GL10.GL_POLYGON_OFFSET_FILL)
            glColor4f(.32f,.85f,.95f,1f)
            glDrawElements(GL10.GL_LINES, edges.capacity(), GL10.GL_UNSIGNED_SHORT, edges)
        }
    }
}
