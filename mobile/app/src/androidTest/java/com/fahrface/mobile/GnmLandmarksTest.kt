package com.fahrface.mobile

import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import androidx.compose.ui.graphics.asImageBitmap
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test

class GnmLandmarksTest {
    @Test fun bundledPortraitMatchesDesktop() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        assertEquals(PackageManager.PERMISSION_DENIED,
            context.checkSelfPermission(android.Manifest.permission.INTERNET))
        val image = context.assets.open("sample_face.jpg").use { BitmapFactory.decodeStream(it) }
        val mesh = GnmLandmarks.predict(context, image.asImageBitmap(), intArrayOf(281, 215, 446, 563))
        assertEquals(729 * 2, mesh.points.size)
        assertTrue(mesh.points.all { it.isFinite() })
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
