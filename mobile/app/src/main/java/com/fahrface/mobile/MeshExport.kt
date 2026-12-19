package com.fahrface.mobile

import kotlin.math.sqrt
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

internal fun vertexNormals(p: FloatArray, t: ShortArray): FloatArray {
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
        }
    }
    for (i in n.indices step 3) {
        val len = sqrt(n[i]*n[i]+n[i+1]*n[i+1]+n[i+2]*n[i+2]).coerceAtLeast(1e-12f)
        for (j in i..i+2) n[j] /= len
    }
    return n
}

internal enum class MeshFormat(val mime: String) {
    OBJ("model/obj"), GLB("model/gltf-binary");

    fun write(head: FittedHead, weights: FloatArray, out: OutputStream) {
        val p = head.blend(weights)
        val n = vertexNormals(p, head.triangles)
        when (this) {
            OBJ -> {
                val writer = out.bufferedWriter()
                for (i in p.indices step 3) writer.write("v ${p[i]} ${p[i+1]} ${p[i+2]}\n")
                for (i in n.indices step 3) writer.write("vn ${n[i]} ${n[i+1]} ${n[i+2]}\n")
                val t = head.triangles
                for (i in t.indices step 3) {
                    val a = t[i]+1
                    val b = t[i+1]+1
                    val c = t[i+2]+1
                    writer.write("f $a//$a $b//$b $c//$c\n")
                }
                writer.flush()
            }
            GLB -> writeGlb(p, n, head.triangles, out)
        }
    }
}

private fun writeGlb(p: FloatArray, n: FloatArray, t: ShortArray, out: OutputStream) {
    val low = FloatArray(3) { Float.POSITIVE_INFINITY }
    val high = FloatArray(3) { Float.NEGATIVE_INFINITY }
    for (i in p.indices) {
        val axis = i % 3
        low[axis] = minOf(low[axis], p[i])
        high[axis] = maxOf(high[axis], p[i])
    }
    val count = p.size / 3
    val bytes = p.size * 4
    val indices = t.size * 2
    val size = bytes * 2 + indices
    val json = """
        {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
         "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2}]}],
         "buffers":[{"byteLength":$size}],
         "bufferViews":[{"buffer":0,"byteLength":$bytes,"target":34962},
            {"buffer":0,"byteOffset":$bytes,"byteLength":$bytes,"target":34962},
            {"buffer":0,"byteOffset":${bytes*2},"byteLength":$indices,"target":34963}],
         "accessors":[{"bufferView":0,"componentType":5126,"count":$count,"type":"VEC3",
            "min":[${low.joinToString()}],"max":[${high.joinToString()}]},
            {"bufferView":1,"componentType":5126,"count":$count,"type":"VEC3"},
            {"bufferView":2,"componentType":5123,"count":${t.size},"type":"SCALAR"}]}
    """.trimIndent().toByteArray()
    // Both chunks must end on four-byte boundaries.
    val jsonBytes = (json.size + 3) and -4
    val binBytes = (size + 3) and -4
    val glb = ByteBuffer.allocate(28 + jsonBytes + binBytes).order(ByteOrder.LITTLE_ENDIAN)
    glb.putInt(0x46546C67).putInt(2).putInt(glb.capacity())
    glb.putInt(jsonBytes).putInt(0x4E4F534A).put(json)
    repeat(jsonBytes - json.size) { glb.put(32.toByte()) }
    glb.putInt(binBytes).putInt(0x004E4942)
    glb.asFloatBuffer().put(p).put(n)
    glb.position(glb.position() + 2 * bytes)
    glb.asShortBuffer().put(t)
    out.write(glb.array())
}
