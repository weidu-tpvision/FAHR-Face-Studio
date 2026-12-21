"""Shared GNM Head v4 triangle-corner layout for Android and web."""
import numpy as np
from gnm.shape.gnm_udim import UdimTile


def facial_layout(head):
    regions = [name for name in head.vertex_group_names if name.endswith("_region")]
    surface = head.vertex_group_indices(*regions, "eye_exteriors", "upper_lip", "lower_lip")
    mask = np.zeros(head.num_vertices, dtype=np.uint8)
    mask[np.asarray(surface)] = 1
    faces = np.asarray(head.triangles)
    tiles = head.triangle_udim_tiles
    eyes = (UdimTile.LEFT_EYE_EXTERIOR, UdimTile.RIGHT_EYE_EXTERIOR)
    keep = np.isin(tiles, [UdimTile.SKIN, *eyes]) & mask[faces].any(axis=1)
    uv = head.triangle_uvs[keep].astype("<f4")
    # Keep per-corner seams. The skin leaves room for both eye tiles on the left.
    assert uv[tiles[keep] == UdimTile.SKIN, :, 0].min() > .21
    for i, tile in enumerate(eyes):
        uv[tiles[keep] == tile] = uv[tiles[keep] == tile] * .20 + [.005, .25 * i]
    assert np.all((uv >= 0) & (uv <= 1))
    return mask, faces[keep].astype("<u2"), uv
