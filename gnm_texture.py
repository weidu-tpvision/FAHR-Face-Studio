"""Bake original RGB photos into a shared GNM skin/eye atlas."""
import base64

import cv2
import numpy as np

SIZE = 1024


def raster(triangles):
    """Yield covered pixel indices, triangle ids and barycentrics in bounded batches."""
    for start in range(0, len(triangles), 512):
        tri = triangles[start:start+512]
        lo = np.maximum(0, np.ceil(tri.min(1))).astype(int)
        hi = np.minimum(SIZE-1, np.floor(tri.max(1))).astype(int)
        widths, heights = np.maximum(hi-lo+1, 0).T
        areas = widths * heights
        if not areas.sum():
            continue
        if areas.sum() > 2_000_000:
            # Very large projected faces should not create a giant temporary array.
            for j in np.flatnonzero(areas):
                for pixels, ids, bary in raster(tri[j:j+1]):
                    yield pixels, ids + start + j, bary
            continue
        ids = np.repeat(np.arange(len(tri)), areas)
        offset = np.arange(len(ids)) - (np.cumsum(areas)-areas)[ids]
        x = lo[ids, 0] + offset % widths[ids]
        y = lo[ids, 1] + offset // widths[ids]
        a, b, c = tri.transpose(1, 2, 0)
        dx, dy = b-a
        ex, ey = c-a
        det = dx*ey-dy*ex
        u, v = x-a[0, ids], y-a[1, ids]
        with np.errstate(divide="ignore", invalid="ignore"):
            wb = (u*ey[ids]-v*ex[ids])/det[ids]
            wc = (v*dx[ids]-u*dy[ids])/det[ids]
            bary = np.column_stack((1-wb-wc, wb, wc))
        keep = (bary >= -1e-6).all(1) & (np.abs(det[ids]) > 1e-8)
        yield y[keep]*SIZE+x[keep], ids[keep]+start, bary[keep].astype(np.float32)


def visibility(vertices, triangles, camera, scale):
    # Rasterize all geometry for occlusion, including hidden teeth and eyelids.
    homogeneous = vertices @ camera.T
    xy = homogeneous[:, :2] / homogeneous[:, 2:]
    center = camera[:2, 2]
    screen = (xy-center) * scale + SIZE/2
    inverse = 1 / vertices[:, 2]
    depth = np.zeros(SIZE*SIZE, np.float32)
    for pixels, ids, weights in raster(screen[triangles]):
        np.maximum.at(depth, pixels, (inverse[triangles[ids]]*weights).sum(1))
    depth = cv2.dilate(depth.reshape(SIZE, SIZE), np.ones((3, 3), np.uint8))
    return depth, homogeneous


def bake(photos, meshes, cameras, triangles, mask, faces, uv):
    triangles = np.asarray(triangles)
    feather = mask.astype(np.float32)
    for _ in range(2):
        edge = feather[faces].min(1) + 1/3
        np.minimum.at(feather, faces, edge[:, None])
    total = np.zeros((SIZE*SIZE, 3), np.float32)
    mass = np.zeros(SIZE*SIZE, np.float32)
    coverage = np.zeros_like(mass)
    samples = list(raster(uv*SIZE-.5))
    for index, (photo, vertices, camera) in enumerate(zip(photos, meshes, cameras)):
        if not np.isfinite(vertices).all() or np.any(vertices[:, 2] <= 0):
            raise ValueError("Invalid fitted geometry")
        height, width = photo.shape[:2]
        scale = SIZE/max(width, height)
        depth, projected = visibility(vertices, triangles, camera, scale)
        normals = np.zeros_like(vertices)
        a, b, c = vertices[triangles].transpose(1, 0, 2)
        np.add.at(normals, triangles, np.cross(b-a, c-a)[:, None, :])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        facing = -np.sum(normals*vertices, axis=1)/np.linalg.norm(vertices, axis=1)
        for pixels, ids, bary in samples:
            corners = faces[ids]
            xyz = np.einsum("ni,nij->nj", bary, projected[corners])
            xy = xyz[:, :2] / xyz[:, 2:]
            screen = (xy-camera[:2, 2]) * scale + SIZE/2
            sx, sy = np.clip(np.rint(screen), 0, SIZE-1).astype(int).T
            visible = (depth[sy, sx] * (xyz[:, 2] - .002) <= 1)
            visible &= ((xy >= 0) & (xy < [width, height])).all(1)
            cosine = np.maximum(0, (facing[corners]*bary).sum(1))
            alpha = visible * (feather[corners]*bary).sum(1) * np.minimum(1, cosine*6)
            weight = alpha * cosine**4 * (2 if index == 0 else 1)
            # OpenCV limits either remap dimension to 32766.
            for first in range(0, len(pixels), 30000):
                sl = slice(first, first+30000)
                rgb = cv2.remap(photo, xy[sl, None, :].astype(np.float32), None,
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                total[pixels[sl]] += rgb[:, 0] * weight[sl, None]
            mass[pixels] += weight
            coverage[pixels] = np.maximum(coverage[pixels], alpha)
    rgb = np.clip(total / np.maximum(mass[:, None], 1e-10), 0, 255).astype(np.uint8)
    skin = rgb[(coverage > .9) & (np.arange(len(mass)) % SIZE > SIZE*.21)]
    if not len(skin):
        raise ValueError("No visible skin in fitted views")
    rgba = np.column_stack((rgb, np.clip(coverage*255, 0, 255))).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", rgba.reshape(SIZE, SIZE, 4)[:, :, [2, 1, 0, 3]])
    if not ok:
        raise ValueError("Texture encoding failed")
    return {"png": "data:image/png;base64," + base64.b64encode(encoded).decode("ascii"),
            "skin": skin.mean(0).round().astype(int).tolist(),
            "indices": faces.ravel().tolist(), "uv": np.rint(uv*65535).astype(np.uint16).ravel().tolist()}
