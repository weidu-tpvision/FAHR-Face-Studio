package com.fahrface.mobile

import android.graphics.Bitmap
import android.graphics.Matrix
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlin.math.*

internal class HeadTexture(val bitmap: Bitmap, val skin: FloatArray)
internal class PhotoView(val points: FloatArray, val cropToImage: Matrix, val photo: Bitmap)

/** UVs are per triangle corner, since a shared position can straddle a seam. */
internal class HeadAtlas(val indices: ShortArray, val uv: FloatArray, private val size: Int) {
    // The bitmap and GL both use the same row order here (row zero at v=0).
    suspend fun bake(head: FittedHead, photos: List<PhotoView>): HeadTexture? {
        require(photos.size == head.projections.size)
        val pixels = IntArray(size * size)
        val weights = if (photos.size > 1) FloatArray(pixels.size) else null
        val coords = FloatArray(uv.size) { uv[it] * size - .5f }
        val reference = if (head.quality == HeadQuality.HIGH && photos.size > 1)
            IntArray(head.vertices.size / 3) else null
        photos.forEachIndexed { index, view ->
            addView(head, index, view, coords, pixels, weights, reference)
        }
        var red = 0
        var green = 0
        var blue = 0
        var count = 0
        for (i in pixels.indices) {
            val rgb = pixels[i]
            if (i % size > .21f*size && (rgb ushr 24) > 230) {
                red += (rgb shr 16) and 255
                green += (rgb shr 8) and 255
                blue += rgb and 255
                count++
            }
        }
        if (count == 0) return null
        val scale = 1f / (count * 255f)
        return HeadTexture(Bitmap.createBitmap(pixels, size, size, Bitmap.Config.ARGB_8888),
            floatArrayOf(red * scale, green * scale, blue * scale, 1f))
    }

    // Estimate a bounded per-channel correction on corresponding, well-exposed vertices.
    private fun exposure(reference: IntArray, camera: HeadProjection, photo: Bitmap, xy: FloatArray,
                         visible: BooleanArray, front: Boolean): FloatArray? {
        val ratios = Array(3) { FloatArray(visible.size) }
        var count = 0
        for (i in visible.indices) {
            if (!visible[i] || camera.facing[i] < .55f) continue
            val color = photo.getPixel(xy[2*i].toInt(), xy[2*i+1].toInt())
            if (color ushr 24 == 0 || (0..2).any { ((color ushr (8*it)) and 255) !in 21..244 }) continue
            if (front) reference[i] = color
            else if (reference[i] != 0) {
                for (j in 0..2) ratios[j][count] = ((reference[i] ushr (8*j)) and 255).toFloat() /
                    ((color ushr (8*j)) and 255)
                count++
            }
        }
        if (count < 64) return null
        return FloatArray(3) { j ->
            ratios[j].sort(0, count)
            ratios[j][count/2].coerceIn(.85f, 1.15f)
        }
    }

    private suspend fun addView(head: FittedHead, index: Int, view: PhotoView, coords: FloatArray,
                                pixels: IntArray, weights: FloatArray?, reference: IntArray?) {
        val camera = head.projections[index]
        val photo = view.photo
        val cropToImage = view.cropToImage
        val xy = camera.imagePoints(cropToImage)
        val visible = camera.inFrame(xy, photo.width, photo.height)
        val normalized = FloatArray(xy.size) { xy[it] / if (it % 2 == 0) photo.width else photo.height }
        camera.excludeOccluded(normalized, head.triangles, visible)
        val gain = reference?.let { exposure(it, camera, photo, xy, visible, index == 0) }
        val alpha = FloatArray(visible.size) { if (camera.surface[it].toInt() != 0) 1f else 0f }
        val rings = if (head.quality == HeadQuality.HIGH) 4 else 2
        repeat(rings) { ring ->
            val previous = alpha.copyOf()
            for (k in indices.indices step 3) {
                val a = indices[k].toInt()
                val b = indices[k+1].toInt()
                val c = indices[k+2].toInt()
                if (minOf(previous[a],previous[b],previous[c]) <= ring.toFloat() / (rings+1)) {
                    for (j in k..k+2) {
                        val i = indices[j].toInt()
                        alpha[i] = minOf(alpha[i], (ring+1f)/(rings+1))
                    }
                }
            }
        }
        for (i in visible.indices) if (!visible[i]) alpha[i] = 0f
        for (k in indices.indices step 3) {
            if (k % 768 == 0) currentCoroutineContext().ensureActive()
            val a = indices[k].toInt()
            val b = indices[k+1].toInt()
            val c = indices[k+2].toInt()
            if (!visible[a] && !visible[b] && !visible[c]) continue
            val ax = coords[2*k]; val ay = coords[2*k+1]
            val bx = coords[2*k+2]; val by = coords[2*k+3]
            val cx = coords[2*k+4]; val cy = coords[2*k+5]
            val det = (bx-ax)*(cy-ay) - (by-ay)*(cx-ax)
            if (abs(det) < 1e-6f) continue
            val left = ceil(minOf(ax,bx,cx)).toInt()
            val right = floor(maxOf(ax,bx,cx)).toInt()
            val top = ceil(minOf(ay,by,cy)).toInt()
            val bottom = floor(maxOf(ay,by,cy)).toInt()
            for (y in top..bottom) for (x in left..right) {
                val v = ((x-ax)*(cy-ay) - (y-ay)*(cx-ax))/det
                val w = ((bx-ax)*(y-ay) - (by-ay)*(x-ax))/det
                val u = 1f-v-w
                if (minOf(u,v,w) < -1e-5f) continue
                val opacity = u*alpha[a] + v*alpha[b] + w*alpha[c]
                if (opacity <= 0f) continue
                // Interpolate in camera space before projecting into the original photo.
                val za = u*camera.depth[a]; val zb = v*camera.depth[b]; val zc = w*camera.depth[c]
                val z = za+zb+zc
                val sx = (za*xy[2*a] + zb*xy[2*b] + zc*xy[2*c])/z
                val sy = (za*xy[2*a+1] + zb*xy[2*b+1] + zc*xy[2*c+1])/z
                if (sx !in 0f..photo.width.toFloat() || sy !in 0f..photo.height.toFloat()) continue
                val rgb = photo.getPixel(sx.toInt().coerceAtMost(photo.width-1),
                    sy.toInt().coerceAtMost(photo.height-1))
                if ((rgb ushr 24) == 0) continue
                val at = y*size+x
                val old = pixels[at]
                val coverage = max(old ushr 24, (opacity*255).roundToInt())
                var color = rgb and 0xffffff
                if (weights != null) {
                    // Prefer the most face-on camera at each texel. Keep the primary
                    // portrait dominant around the eyes and mouth to limit ghosting.
                    val f = camera.facing
                    val cosine = (u*f[a]+v*f[b]+w*f[c]).coerceAtLeast(.02f)
                    val square = cosine*cosine
                    val weight = square*square*opacity*opacity * if (index == 0) 2f else 1f
                    weights[at] += weight
                    val fraction = weight / weights[at]
                    color = 0
                    for (shift in 0..16 step 8) {
                        val from = (old shr shift) and 255
                        val raw = (rgb shr shift) and 255
                        val to = if (gain == null) raw else (raw * gain[shift/8]).roundToInt().coerceAtMost(255)
                        color = color or ((from + fraction*(to-from)).roundToInt() shl shift)
                    }
                }
                pixels[at] = color or (coverage shl 24)
            }
        }
    }
}
