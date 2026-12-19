package com.fahrface.mobile

import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.*

internal data class FaceMotion(val yaw: Float, val pitch: Float, val roll: Float, val weights: FloatArray)

/** Runs on the CameraX analysis thread. Fit a scaled view of the neutral head,
 * then explain the remaining landmark motion with the six GNM displacements. */
internal class FaceMotionTracker(private val head: FittedHead) {
    private val ids = head.landmarkIds
    private val basis = Array(4) { axis ->
        DoubleArray(ids.size) { if (axis == 0) 1.0 else head.vertices[3*ids[it]+axis-1].toDouble() }
    }
    private val triangular = Array(4) { DoubleArray(4) }

    private fun dot(a: DoubleArray, b: DoubleArray): Double {
        var sum = 0.0
        for (i in a.indices) sum += a[i]*b[i]
        return sum
    }

    // Factor the fixed [1, x, y, z] matrix once. All subsequent fits are projections.
    init {
        for (i in basis.indices) {
            val row = basis[i]
            for (j in 0 until i) {
                val d = dot(basis[j], row)
                triangular[j][i] = d
                for (k in row.indices) row[k] -= d * basis[j][k]
            }
            val length = sqrt(dot(row, row))
            triangular[i][i] = length
            for (k in row.indices) row[k] /= length
        }
    }

    private fun project(residual: DoubleArray): DoubleArray {
        val camera = DoubleArray(4)
        for (j in basis.indices) {
            val d = dot(basis[j], residual)
            camera[j] = d
            for (i in residual.indices) residual[i] -= d * basis[j][i]
        }
        for (i in 3 downTo 0) {
            for (j in i+1..3) camera[i] -= triangular[i][j]*camera[j]
            camera[i] /= triangular[i][i]
        }
        return camera
    }

    private val targets = Array(expressionNames.size) { index ->
        val target = head.blend(FloatArray(expressionNames.size).apply { this[index] = 1f })
        Array(3) { axis ->
            DoubleArray(ids.size) { i -> target[3*ids[i]+axis].toDouble() }.also { project(it) }
        }
    }
    private val reset = AtomicBoolean(true)
    private var reference = DoubleArray(0)
    private var center = DoubleArray(3)
    private var previous: FaceMotion? = null

    fun recenter() = reset.set(true)

    fun track(points: FloatArray?): FaceMotion? {
        if (points == null || points.size != ids.size*2 || points.any { !it.isFinite() }) {
            recenter()
            return null
        }
        // Undo the preview mirror and convert screen Y to the model's Y-up convention.
        val residual = Array(2) { axis -> DoubleArray(ids.size) { -points[2*it+axis].toDouble() } }
        val camera = Array(2) { project(residual[it]) }
        for (axis in 0..1) {
            val row = camera[axis]
            val scale = sqrt(row[1]*row[1]+row[2]*row[2]+row[3]*row[3])
            if (scale < 0.01) {
                recenter()
                return null
            }
            for (j in 1..3) row[j] /= scale
            for (i in ids.indices) residual[axis][i] /= scale
        }
        val x = camera[0]
        val y = camera[1]
        val angles = doubleArrayOf(
            atan2(x[2]*y[3]-x[3]*y[2], x[1]*y[2]-x[2]*y[1]),
            asin((x[3]*y[1]-x[1]*y[3]).coerceIn(-1.0,1.0)),
            -atan2(y[1],x[1])
        )
        val error = residual[0] + residual[1]
        if (reset.getAndSet(false)) {
            center = angles
            reference = error.copyOf()
            previous = null
        }
        for (i in error.indices) error[i] -= reference[i]

        // Project targets into the current camera and solve bounded least squares.
        val columns = Array(targets.size) { j ->
            val t = targets[j]
            DoubleArray(error.size) { k ->
                val row = camera[k / ids.size]
                val i = k % ids.size
                row[1]*t[0][i] + row[2]*t[1][i] + row[3]*t[2][i]
            }
        }
        val norms = DoubleArray(columns.size) { dot(columns[it], columns[it]) }
        val weights = FloatArray(columns.size)
        repeat(8) {
            for (j in columns.indices) {
                val col = columns[j]
                val old = weights[j]
                val next = ((dot(col, error) + old*norms[j]) / (norms[j]*1.03 + 1e-10))
                    .coerceIn(0.0,1.0).toFloat()
                for (i in error.indices) error[i] -= (next-old)*col[i]
                weights[j] = next
            }
        }
        val last = previous
        for (i in weights.indices) {
            val value = ((weights[i] - .05f) / .95f).coerceAtLeast(0f)
            weights[i] = .65f*value + .35f*(last?.weights?.get(i) ?: 0f)
        }
        fun angle(i: Int, old: Float): Float {
            val delta = angles[i]-center[i]
            val degrees = Math.toDegrees(atan2(sin(delta),cos(delta))).toFloat()
            return .6f*degrees.coerceIn(-65f,65f) + .4f*old
        }
        return FaceMotion(angle(0,last?.yaw ?: 0f), angle(1,last?.pitch ?: 0f),
            angle(2,last?.roll ?: 0f), weights).also { previous = it }
    }
}
