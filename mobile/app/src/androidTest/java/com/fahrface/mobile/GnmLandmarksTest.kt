package com.fahrface.mobile

import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import androidx.compose.ui.graphics.asImageBitmap
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test

class GnmLandmarksTest {
    @Test fun liveTrackingFollowsMirroredMotionAndReacquires() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val image = context.assets.open("sample_face.jpg").use { BitmapFactory.decodeStream(it) }
        val frame = android.graphics.Bitmap.createBitmap(480, 480, android.graphics.Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(frame)
        fun draw(x: Int) {
            canvas.drawColor(android.graphics.Color.BLACK)
            canvas.drawBitmap(image, null, android.graphics.Rect(x, 40, x + 400, 440), null)
        }
        LiveMeshTracker(context).use { tracker ->
            draw(0)
            val first = checkNotNull(tracker.analyze(frame))
            draw(80)
            val next = checkNotNull(tracker.analyze(frame))
            assertEquals(1458, next.size)
            assertTrue(next.all { it.isFinite() })
            assertEquals(80f / 480, first[0] - next[0], 0.035f)
            assertEquals(first[1], next[1], 0.035f)
            canvas.drawColor(android.graphics.Color.BLACK)
            assertNull(tracker.analyze(frame))
            draw(0)
            val again = checkNotNull(tracker.analyze(frame))
            assertArrayEquals(first, again, 0.002f)
        }
    }

    @Test fun bundledPortraitMatchesDesktop() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        assertEquals(PackageManager.PERMISSION_DENIED,
            context.checkSelfPermission(android.Manifest.permission.INTERNET))
        val image = context.assets.open("sample_face.jpg").use { BitmapFactory.decodeStream(it) }
        val mesh = GnmLandmarks.predict(context, image.asImageBitmap(), intArrayOf(281, 215, 446, 563))
        assertEquals(729 * 2, mesh.points.size)
        assertTrue(mesh.points.all { it.isFinite() })
        val head = HeadReconstruction.fit(context, mesh.points)
        assertEquals(17821 * 3, head.vertices.size)
        assertEquals(35324 * 3, head.triangles.size)
        assertTrue(head.triangles.all { it.toInt() in 0 until 17821 })
        assertTrue(head.vertices.all { it.isFinite() })
        android.util.Log.i("GNMFit", "Mean residual in pixels: rigid=${head.rigidErrorPx}, fitted=${head.meanErrorPx}")
        assertTrue(head.meanErrorPx < head.rigidErrorPx)
        assertTrue(head.meanErrorPx < 10)
        val weights = FloatArray(expressionNames.size)
        assertTrue(head.vertices.contentEquals(head.blend(weights)))
        val targets = weights.indices.map { index ->
            val target = head.blend(weights.copyOf().apply { this[index] = 1f })
            assertTrue(target.all { it.isFinite() })
            assertTrue(target.indices.any { kotlin.math.abs(target[it] - head.vertices[it]) > .001f })
            target
        }
        weights[0] = 1f
        weights[1] = 1f
        val mixed = head.blend(weights)
        assertTrue(mixed.indices.all {
            kotlin.math.abs(mixed[it] - (targets[0][it] + targets[1][it]) / 2) < 1e-6f
        })
        for (format in MeshFormat.entries) {
            val file = java.io.File(context.cacheDir, "expression.${format.name.lowercase()}")
            file.outputStream().use { format.write(head, weights, it) }
            if (format == MeshFormat.OBJ) {
                file.bufferedReader().use {
                    for (i in mixed.indices step 3) {
                        assertEquals("v ${mixed[i]} ${mixed[i+1]} ${mixed[i+2]}", it.readLine())
                    }
                }
            } else {
                val bytes = java.nio.ByteBuffer.wrap(file.readBytes()).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                assertEquals(bytes.capacity(), bytes.getInt(8))
                bytes.position(28 + bytes.getInt(12))
                val positions = FloatArray(mixed.size)
                bytes.asFloatBuffer().get(positions)
                assertArrayEquals(mixed, positions, 0f)
            }
            file.inputStream().use {
                val header = ByteArray(4)
                assertEquals(4, it.read(header))
                if (format == MeshFormat.GLB) assertEquals("glTF", String(header))
                else assertTrue(String(header).startsWith("v "))
            }
        }
        // A different landmark shape must produce a different canonical head.
        val wide = mesh.points.copyOf()
        for (i in wide.indices step 2) wide[i] = 224f + 1.10f * (wide[i] - 224f)
        val wider = HeadReconstruction.fit(context, wide)
        assertTrue(head.vertices.indices.any { kotlin.math.abs(head.vertices[it]-wider.vertices[it]) > .001f })
        // Google Python Edge XXS reference on the same JPEG and YuNet box.
        // Tolerate small JPEG decoding and bilinear sampling differences.
        val expected = mapOf(
            0 to (513.8f to 513.0f), 50 to (645.2f to 475.8f),
            100 to (597.0f to 752.2f), 200 to (599.7f to 447.3f),
            300 to (528.5f to 642.1f), 400 to (330.7f to 418.1f),
            500 to (413.4f to 607.5f), 728 to (497.5f to 617.9f)
        )
        for ((i, point) in expected) {
            assertEquals("x at $i", point.first, 166.2f + mesh.points[2*i] * 675.6f/448, 5f)
            assertEquals("y at $i", point.second, 158.7f + mesh.points[2*i+1] * 675.6f/448, 5f)
        }
    }
}
