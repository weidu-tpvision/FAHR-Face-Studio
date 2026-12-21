package com.fahrface.mobile

import android.graphics.Bitmap
import android.graphics.Matrix
import kotlin.math.floor

/** Original GNM crop coordinates, camera depths in metres and facial surface membership. */
internal class HeadProjection(val xy: FloatArray, val depth: FloatArray, val surface: ByteArray,
                              val facing: FloatArray = FloatArray(depth.size) { 1f }) {
    fun sample(
        triangles: ShortArray, cropToImage: Matrix, imageToCrop: Matrix,
        width: Int, height: Int, heatmap: Bitmap
    ): IntArray {
        // Model pixel zero is the center of the first Android bitmap pixel.
        val uv = imagePoints(cropToImage)
        val valid = inFrame(uv, width, height)
        imageToCrop.mapPoints(uv)
        excludeOccluded(uv, triangles, valid)
        val pixels = IntArray(heatmap.width * heatmap.height)
        heatmap.getPixels(pixels, 0, heatmap.width, 0, 0, heatmap.width, heatmap.height)
        return IntArray(depth.size) { i ->
            if (!valid[i]) 0 else {
                val x = (uv[2*i] * heatmap.width).toInt().coerceAtMost(heatmap.width - 1)
                val y = (uv[2*i+1] * heatmap.height).toInt().coerceAtMost(heatmap.height - 1)
                pixels[y * heatmap.width + x]
            }
        }
    }

    fun imagePoints(cropToImage: Matrix) =
        FloatArray(xy.size) { xy[it] + .5f }.also { cropToImage.mapPoints(it) }

    fun inFrame(uv: FloatArray, width: Int, height: Int) = BooleanArray(depth.size) { i ->
        surface[i].toInt() != 0 && depth[i] > 0f &&
            uv[2*i] >= 0 && uv[2*i] < width && uv[2*i+1] >= 0 && uv[2*i+1] < height
    }

    // Bin candidate vertices, then test each at its exact projection against all
    // overlapping triangles, including occluders outside the facial surface mask.
    fun excludeOccluded(uv: FloatArray, triangles: ShortArray, valid: BooleanArray) {
        val size = 32
        fun tile(value: Float) = floor(value * size).toInt()
        val bins = IntArray(size * size) { -1 }
        val next = IntArray(depth.size)
        for (i in depth.indices) {
            val x = uv[2*i]
            val y = uv[2*i+1]
            if (!valid[i] || !(x >= 0 && x < 1 && y >= 0 && y < 1)) {
                valid[i] = false
                continue
            }
            val cell = tile(y)*size + tile(x)
            next[i] = bins[cell]
            bins[cell] = i
        }
        for (k in triangles.indices step 3) {
            val a = triangles[k].toInt()
            val b = triangles[k+1].toInt()
            val c = triangles[k+2].toInt()
            if (minOf(depth[a], depth[b], depth[c]) <= 0f) continue
            val ax = uv[2*a]; val ay = uv[2*a+1]
            val bx = uv[2*b]; val by = uv[2*b+1]
            val cx = uv[2*c]; val cy = uv[2*c+1]
            val dx = bx-ax; val dy = by-ay
            val ex = cx-ax; val ey = cy-ay
            val det = dx*ey-dy*ex
            if (kotlin.math.abs(det) < 1e-12f) continue
            val left = maxOf(0, tile(minOf(ax,bx,cx)))
            val right = minOf(size-1, tile(maxOf(ax,bx,cx)))
            val top = maxOf(0, tile(minOf(ay,by,cy)))
            val bottom = minOf(size-1, tile(maxOf(ay,by,cy)))
            for (y in top..bottom) for (x in left..right) {
                var index = bins[y*size+x]
                while (index >= 0) {
                    val i = index
                    index = next[i]
                    if (!valid[i] || i == a || i == b || i == c) continue
                    val u = uv[2*i]-ax
                    val v = uv[2*i+1]-ay
                    val wb = (u*ey-v*ex)/det
                    val wc = (v*dx-u*dy)/det
                    val wa = 1f-wb-wc
                    if (minOf(wa,wb,wc) < -1e-6f) continue
                    // Perspective-correct interpolation with 0.1 mm tolerance.
                    val z = 1f / (wa/depth[a] + wb/depth[b] + wc/depth[c])
                    if (z < depth[i] - .0001f) valid[i] = false
                }
            }
        }
    }
}
