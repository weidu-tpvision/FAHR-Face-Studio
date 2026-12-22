package com.fahrface.mobile

import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import androidx.compose.ui.graphics.asImageBitmap
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test

class GnmLandmarksTest {
    @Test fun sharedShapeAndThreeViewTexture() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val image = context.assets.open("sample_face.jpg").use { BitmapFactory.decodeStream(it) }
        val prepared = prepareSide(context, image)
        assertEquals(896, prepared.photo.width)
        val reference = HeadReconstruction.fit(context, prepared.points)
        // Generate observations with known yaw, and one distinct color per camera.
        fun view(yaw: Double, color: Int): PhotoView {
            val c = kotlin.math.cos(yaw)
            val s = kotlin.math.sin(yaw)
            val p = reference.vertices
            val points = FloatArray(2 * reference.landmarkIds.size)
            for ((i, id) in reference.landmarkIds.withIndex()) {
                val x = p[3*id]
                val y = p[3*id+1] - .27
                val z = p[3*id+2] - .12
                val scale = 896 / (.58 + s*x - c*z)
                points[2*i] = (224 + scale*(c*x+s*z)).toFloat()
                points[2*i+1] = (224 - scale*y).toFloat()
            }
            val photo = android.graphics.Bitmap.createBitmap(448,448,android.graphics.Bitmap.Config.ARGB_8888)
            photo.eraseColor(color)
            return PhotoView(points, android.graphics.Matrix(), photo)
        }
        val photos = listOf(view(0.0, android.graphics.Color.RED), view(-.6, android.graphics.Color.GREEN),
            view(.6, android.graphics.Color.BLUE))
        val two = HeadReconstruction.fitViews(context, photos.take(2).map { it.points })
        assertEquals(2, two.projections.size)
        val three = HeadReconstruction.fitViews(context, photos.map { it.points })
        assertEquals(3, three.projections.size)
        assertEquals(HeadQuality.FAST, three.quality)
        val high = HeadReconstruction.fitViews(context, photos.map { it.points }, HeadQuality.HIGH)
        assertEquals(HeadQuality.HIGH, high.quality)
        assertEquals(3, high.projections.size)
        assertTrue(high.vertices.all { it.isFinite() })
        assertFalse(high.vertices.contentEquals(three.vertices))
        assertEquals(2048, checkNotNull(high.atlas.bake(high, photos)).bitmap.width)
        assertFalse(two.vertices.contentEquals(three.vertices))
        for ((i, camera) in three.projections.withIndex()) {
            val expected = photos[i].points
            val error = three.landmarkIds.mapIndexed { j, id ->
                kotlin.math.hypot(camera.xy[2*id] - expected[2*j], camera.xy[2*id+1] - expected[2*j+1])
            }.average()
            assertTrue("View $i residual $error", error < 4)
        }
        val atlas = checkNotNull(three.atlas.bake(three, photos)).bitmap
        val counts = IntArray(3)
        for (y in 0 until 1024 step 2) for (x in 0 until 1024 step 2) {
            val rgb = atlas.getPixel(x,y)
            if (rgb ushr 24 < 200) continue
            for (i in 0..2) if (((rgb ushr (8*i)) and 255) > 145) counts[i]++
        }
        assertTrue(counts.contentToString(), counts.all { it > 100 })
        assertTrue(runCatching { HeadReconstruction.fitViews(context, List(4) { prepared.points }) }
            .exceptionOrNull() is IllegalArgumentException)
    }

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

    @Test fun attentionRejectsHiddenMaskedAndOutOfCropSamples() {
        val map = android.graphics.Bitmap.createBitmap(10, 10, android.graphics.Bitmap.Config.ARGB_8888)
        map.eraseColor(android.graphics.Color.RED)
        map.setPixel(3, 3, android.graphics.Color.GREEN)
        val projection = HeadProjection(
            floatArrayOf(0f,0f, 9f,0f, 0f,9f, 3f,3f, 3f,3f, 10f,2f, 7f,7f, -1f,0f),
            floatArrayOf(1f,1f,1f, 1.1f,.9f,.9f,.9f,.9f),
            byteArrayOf(0,0,0, 1,1,1,0,1))
        val crop = android.graphics.Matrix().apply { setScale(.1f, .1f) }
        val colors = projection.sample(shortArrayOf(0,1,2), android.graphics.Matrix(), crop, 20, 20, map)
        assertArrayEquals(intArrayOf(0,0,0, 0,android.graphics.Color.GREEN,0,0,0), colors)
    }

    @Test fun motionSeparatesPoseFromExpressionsAndRecenters() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val image = context.assets.open("sample_face.jpg").use { BitmapFactory.decodeStream(it) }
        val mesh = GnmLandmarks.predict(context, image.asImageBitmap(), intArrayOf(281, 215, 446, 563))
        val head = HeadReconstruction.fit(context, mesh.points).neutral()
        val driver = FaceMotionTracker(head)
        fun project(vertices: FloatArray, yaw: Float = 0f, pitch: Float = 0f, roll: Float = 0f): FloatArray {
            val m = FloatArray(16)
            android.opengl.Matrix.setRotateM(m, 0, roll, 0f, 0f, 1f)
            android.opengl.Matrix.rotateM(m, 0, pitch, 1f, 0f, 0f)
            android.opengl.Matrix.rotateM(m, 0, yaw, 0f, 1f, 0f)
            return FloatArray(head.landmarkIds.size * 2) { i ->
                val k = 3 * head.landmarkIds[i/2]
                val axis = i % 2
                val value = m[axis]*vertices[k]+m[axis+4]*vertices[k+1]+m[axis+8]*vertices[k+2]
                (if (axis == 0) .5f else 1.3f) - 3f*value
            }
        }
        val neutral = project(head.vertices)
        for (index in expressionNames.indices) {
            driver.recenter()
            assertTrue(driver.track(neutral)!!.weights.all { it == 0f })
            val points = project(head.blend(FloatArray(6).apply { this[index] = 1f }))
            repeat(5) { driver.track(points) }
            val weights = driver.track(points)!!.weights
            assertTrue("${expressionNames[index]} ${weights.toList()}", weights[index] > .65f)
        }
        driver.recenter()
        driver.track(neutral)
        val turned = project(head.vertices, yaw = 23f)
        repeat(5) { driver.track(turned) }
        val motion = driver.track(turned)!!
        assertEquals(-23f, motion.yaw, 1f)
        assertTrue(motion.weights.all { it < .01f })
        assertNull(driver.track(null))
        assertEquals(0f, driver.track(turned)!!.yaw, .01f)
        driver.recenter()
        driver.track(neutral)
        val tilted = project(head.vertices, pitch = 15f, roll = -12f)
        repeat(5) { driver.track(tilted) }
        assertEquals(15f, driver.track(tilted)!!.pitch, 1f)
        assertEquals(12f, driver.track(tilted)!!.roll, 1f)
        LiveMeshTracker(context).use { tracker ->
            driver.recenter()
            val sample = checkNotNull(tracker.analyze(image))
            assertTrue(driver.track(sample)!!.weights.all { it == 0f })
            val matrix = android.graphics.Matrix().apply { postRotate(12f) }
            val rotated = android.graphics.Bitmap.createBitmap(image, 0, 0, image.width, image.height, matrix, true)
            repeat(4) { driver.track(tracker.analyze(rotated)) }
            val measured = driver.track(tracker.analyze(rotated))!!
            assertEquals(12f, measured.roll, 4f)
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
        val projected = head.projection.xy
        val error = head.landmarkIds.indices.map { i ->
            val j = 2 * head.landmarkIds[i]
            kotlin.math.hypot(projected[j]-mesh.points[2*i], projected[j+1]-mesh.points[2*i+1])
        }.average()
        assertEquals(head.meanErrorPx, error, .001)
        val (_, transform) = OnDeviceAiEngine.alignAndCropFace(image, intArrayOf(281,215,446,563),
            400f to 400f, 600f to 440f)
        val eyes = floatArrayOf(400f,400f,600f,440f)
        transform.mapPoints(eyes)
        assertEquals(eyes[1], eyes[3], 1e-5f)
        val mapped = head.projection.sample(head.triangles, mesh.cropToImage, transform,
            image.width, image.height, image)
        assertTrue(mapped.count { it != 0 } in 1000..15000)
        assertSame(head.projection, head.neutral().projection)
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
