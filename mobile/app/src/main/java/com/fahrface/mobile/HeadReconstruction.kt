package com.fahrface.mobile

import android.content.Context
import android.opengl.Matrix
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.FileInputStream
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.*

// Binary asset order matches expression_targets() in gnm_expressions.py.
internal val expressionNames = listOf("Smile", "Surprise", "Pucker", "Frown", "Left wink", "Right wink")

internal enum class HeadQuality(val label: String, val blocks: Int, val textureSize: Int) {
    FAST("Fast", 1, 1024),
    HIGH("High Quality", 2, 2048)
}

internal data class FittedHead(
    val vertices: FloatArray,
    val triangles: ShortArray,
    val meanErrorPx: Double,
    val rigidErrorPx: Double,
    val landmarkIds: IntArray,
    val projections: List<HeadProjection>,
    val atlas: HeadAtlas,
    val quality: HeadQuality,
    private val photographedExpression: FloatArray,
    private val offsets: Array<FloatArray>
) {
    val projection get() = projections.first()

    // Camera motion replaces the portrait expression while keeping the fitted identity.
    fun neutral(): FittedHead {
        fun subtract(a: FloatArray) = FloatArray(a.size) { a[it] - photographedExpression[it] }
        val targets = Array(offsets.size) { i ->
            FloatArray(vertices.size) { offsets[i][it] + photographedExpression[it] }
        }
        return copy(vertices = subtract(vertices), photographedExpression = FloatArray(vertices.size),
            offsets = targets)
    }

    fun blend(weights: FloatArray): FloatArray {
        require(weights.size == offsets.size && weights.all { it in 0f..1f })
        val result = vertices.copyOf()
        val scale = weights.sum().coerceAtLeast(1f)
        for (i in weights.indices) {
            if (weights[i] == 0f) continue
            val fraction = weights[i] / scale
            val delta = offsets[i]
            for (j in result.indices) result[j] += fraction * delta[j]
        }
        return result
    }
}

/** Fits the bundled Google GNM v4 basis to the original Edge XXS crop coordinates.
 * Pose is a nuisance parameter. The viewer receives the fitted head in canonical space.
 */
internal object HeadReconstruction {
    private const val BLOCK_MODES = 84
    private const val POSE = 6
    private const val VERTICES = 17821
    private const val FOCAL = 896.0 // estimated focal length in 448px crop coordinates

    private const val BLOCK_IDENTITY = 48

    private class View(val points: FloatArray, modes: Int) {
        val rotation = FloatArray(16).also { Matrix.setIdentityM(it, 0) }
        val coeff = DoubleArray(modes)
        var tx = 0.0
        var ty = 0.0
        var distance = 0.55
        var rigidError = 0.0
        var error = 0.0
    }

    suspend fun fit(context: Context, points: FloatArray) = fitViews(context, listOf(points))

    suspend fun fitViews(context: Context, observations: List<FloatArray>,
                         quality: HeadQuality = HeadQuality.FAST): FittedHead = withContext(Dispatchers.Default) {
        require(observations.size in 1..3)
        require(observations.all { it.size == GnmLandmarks.COUNT * 2 && it.all(Float::isFinite) })
        val modes = BLOCK_MODES * quality.blocks
        val identities = BLOCK_IDENTITY * quality.blocks
        val views = observations.map { View(it, modes) }
        val data = context.assets.openFd("gnm_head_v4.bin").use { asset ->
            FileInputStream(asset.fileDescriptor).channel.use {
                it.map(FileChannel.MapMode.READ_ONLY, asset.startOffset, asset.declaredLength)
                    .order(ByteOrder.LITTLE_ENDIAN)
            }
        }
        check(data.int == 0x344d4e47 && data.int == VERTICES && data.int == 35324 &&
            data.int == GnmLandmarks.COUNT && data.int == BLOCK_MODES)
        val ids = IntArray(GnmLandmarks.COUNT) { data.short.toInt() }
        val triangles = ShortArray(35324 * 3) { data.short }
        val template = FloatArray(VERTICES * 3) { data.float }
        val basis = data.asShortBuffer()
        val basisBytes = template.size * BLOCK_MODES * 2
        val extension = data.duplicate().order(ByteOrder.LITTLE_ENDIAN).apply {
            position(limit() - basisBytes)
        }.asShortBuffer()
        // The solver expects all shared identity columns before the per-view expressions.
        val block = ShortArray(modes * 3)
        fun loadRow(vertex: Int) {
            basis.position(vertex * BLOCK_MODES * 3)
            if (quality == HeadQuality.FAST) {
                basis.get(block)
                return
            }
            extension.position(vertex * BLOCK_MODES * 3)
            val idSize = BLOCK_IDENTITY * 3
            val expSize = (BLOCK_MODES - BLOCK_IDENTITY) * 3
            basis.get(block, 0, idSize)
            extension.get(block, idSize, idSize)
            basis.get(block, 2*idSize, expSize)
            extension.get(block, 2*idSize + expSize, expSize)
        }
        // Cache only landmark rows during optimization. The full basis stays memory mapped.
        val rows = Array(ids.size) { i ->
            loadRow(ids[i])
            DoubleArray(modes * 3) { j -> block[j] * 1e-6 }
        }
        // First estimate rigid pose. Then jointly refine shape, expression and pose.
        for (iteration in 0..9) {
            ensureActive()
            val n = if (iteration < 4) POSE else POSE + modes
            // Accumulate local normal equations into one system. Only the identity
            // columns are shared. Each photo has its own pose and expression.
            val shared = if (n == POSE) 0 else identities
            val total = shared + views.size * (n - shared)
            val system = Array(total) { DoubleArray(total) }
            val gradient = DoubleArray(total)
            val columns = Array(views.size) { i ->
                val base = shared + i * (n - shared)
                IntArray(n) { j ->
                    when {
                        j < POSE -> base + j
                        j < POSE + shared -> j - POSE
                        else -> base + j - shared
                    }
                }
            }
            views.forEachIndexed { index, view -> with(view) {
                ensureActive()
                val lhs = Array(n) { DoubleArray(n) }
                val rhs = DoubleArray(n)
                val u = DoubleArray(n)
                val v = DoubleArray(n)
                error = 0.0
                for (i in ids.indices) {
                    val row = rows[i]
                    val base = 3 * ids[i]
                    var x = template[base].toDouble()
                    var y = template[base+1] - 0.27
                    var z = template[base+2] - 0.12
                    for (j in coeff.indices) {
                        x += coeff[j] * row[3*j]
                        y += coeff[j] * row[3*j+1]
                        z += coeff[j] * row[3*j+2]
                    }
                    val r = rotation
                    val a = r[0]*x + r[4]*y + r[8]*z
                    val b = r[1]*x + r[5]*y + r[9]*z
                    val c = r[2]*x + r[6]*y + r[10]*z
                    val depth = max(0.1, distance - c)
                    val k = FOCAL / depth
                    val px = (a+tx)/depth
                    val py = (b+ty)/depth
                    val du = points[2*i] - 224.0 - FOCAL*px
                    val dv = 224.0 - points[2*i+1] - FOCAL*py
                    val residual = hypot(du,dv)
                    error += residual
                    if (iteration == 9) continue
                    // Projection Jacobian for incremental rotation, translation and depth.
                    u[0]=k*px*b; u[1]=k*(c-px*a); u[2]=-k*b
                    v[0]=k*(py*b-c); v[1]=-k*py*a; v[2]=k*a
                    u[3]=k; u[4]=0.0; u[5]=-k*px
                    v[3]=0.0; v[4]=k; v[5]=-k*py
                    for (j in POSE until n) {
                        val offset = (j-POSE)*3
                        val dx=row[offset]; val dy=row[offset+1]; val dz=row[offset+2]
                        val dc = r[2]*dx+r[6]*dy+r[10]*dz
                        u[j] = k*(r[0]*dx+r[4]*dy+r[8]*dz+px*dc)
                        v[j] = k*(r[1]*dx+r[5]*dy+r[9]*dz+py*dc)
                    }
                    // Downweight occlusions and unreliable predictions at the silhouette.
                    val weight = min(1.0, 8.0 / max(residual, 1e-6))
                    for (j in 0 until n) {
                        val wu = weight*u[j]
                        val wv = weight*v[j]
                        rhs[j] += wu*du + wv*dv
                        val line = lhs[j]
                        for (l in 0..j) line[l] += wu*u[l] + wv*v[l]
                    }
                }
                error /= ids.size
                if (iteration == 4) rigidError = error
                if (iteration == 9) return@forEachIndexed
                val map = columns[index]
                for (j in 0 until n) {
                    val col = map[j]
                    gradient[col] += rhs[j]
                    for (l in 0..j) {
                        val other = map[l]
                        system[max(col, other)][min(col, other)] += lhs[j][l]
                    }
                    if (j >= POSE && (col >= shared || index == 0)) {
                        system[col][col] += 100.0
                        gradient[col] -= 100.0 * coeff[j-POSE]
                    }
                }
            } }
            if (iteration == 9) break
            for (j in 0 until total) system[j][j] += .001 * system[j][j] + 1e-6
            solve(system, gradient)
            views.forEachIndexed { index, view -> with(view) {
                val rhs = DoubleArray(n) { gradient[columns[index][it]] }
                val angle = sqrt(rhs[0]*rhs[0]+rhs[1]*rhs[1]+rhs[2]*rhs[2])
                if (angle > 1e-8) {
                    val delta = FloatArray(16)
                    Matrix.setRotateM(delta,0,Math.toDegrees(min(0.45,angle)).toFloat(),
                        rhs[0].toFloat(),rhs[1].toFloat(),rhs[2].toFloat())
                    Matrix.multiplyMM(rotation,0,delta,0,rotation.copyOf(),0)
                }
                tx += rhs[3]
                ty += rhs[4]
                distance = (distance+rhs[5]).coerceIn(0.24,2.0)
                for (j in POSE until n) {
                    coeff[j-POSE] = (coeff[j-POSE]+rhs[j]).coerceIn(-3.0,3.0)
                }
            } }
        }
        views.forEachIndexed { i, view ->
            check(view.error < 25.0) { "Poor fit for photo ${i+1}. Try a clearer view with a smaller turn." }
        }
        data.position(data.position() + basisBytes)
        val mask = ByteArray(VERTICES)
        val targets = data.asFloatBuffer()
        data.position(data.position() + template.size * expressionNames.size * 4)
        data.get(mask)
        val count = data.int
        check(count in 1..triangles.size/3 && data.remaining() == count * 30 + basisBytes)
        val atlas = HeadAtlas(ShortArray(count * 3) { data.short }, FloatArray(count * 6) { data.float },
            quality.textureSize)
        val offsets = Array(expressionNames.size) { FloatArray(template.size).also { targets.get(it) } }
        val photographed = FloatArray(template.size)
        val shapes = views.map { template.copyOf() }
        for (i in 0 until VERTICES) {
            if (i % 512 == 0) ensureActive()
            loadRow(i)
            for (axis in 0..2) {
                var identity = 0.0
                for (j in 0 until identities) identity += views.first().coeff[j]*block[3*j+axis]
                for (v in views.indices) {
                    var expression = 0.0
                    for (j in identities until modes) expression += views[v].coeff[j]*block[3*j+axis]
                    val at = 3*i+axis
                    shapes[v][at] += ((identity+expression)*1e-6).toFloat()
                    if (v == 0) {
                        photographed[at] = (expression*1e-6).toFloat()
                        for (delta in offsets) delta[at] -= photographed[at]
                    }
                }
            }
        }
        val projections = views.mapIndexed { index, view -> with(view) {
            val shape = shapes[index]
            val normals = vertexNormals(shape, triangles)
            val facing = FloatArray(VERTICES)
            val xy = FloatArray(2 * VERTICES)
            val depths = FloatArray(VERTICES)
            val r = rotation
            for (i in depths.indices) {
                val x = shape[3*i].toDouble()
                val y = shape[3*i+1] - 0.27
                val z = shape[3*i+2] - 0.12
                val depth = distance - (r[2]*x + r[6]*y + r[10]*z)
                facing[i] = (r[2]*normals[3*i]+r[6]*normals[3*i+1]+r[10]*normals[3*i+2]).coerceIn(0f,1f)
                depths[i] = depth.toFloat()
                xy[2*i] = (224 + FOCAL*(r[0]*x + r[4]*y + r[8]*z + tx)/depth).toFloat()
                xy[2*i+1] = (224 - FOCAL*(r[1]*x + r[5]*y + r[9]*z + ty)/depth).toFloat()
            }
            HeadProjection(xy, depths, mask, facing)
        } }
        FittedHead(shapes.first(), triangles, views.first().error, views.first().rigidError, ids,
            projections, atlas, quality, photographed, offsets)
    }

    // In-place Cholesky solve using the lower triangle of the regularized normal matrix.
    private fun solve(a: Array<DoubleArray>, b: DoubleArray) {
        for (i in b.indices) {
            for (j in 0..i) {
                var value = a[i][j]
                for (k in 0 until j) value -= a[i][k] * a[j][k]
                a[i][j] = if (i == j) sqrt(value) else value / a[j][j]
            }
            for (j in 0 until i) b[i] -= a[i][j]*b[j]
            b[i] /= a[i][i]
        }
        for (i in b.indices.reversed()) {
            for (j in i+1 until b.size) b[i] -= a[j][i]*b[j]
            b[i] /= a[i][i]
        }
    }
}
