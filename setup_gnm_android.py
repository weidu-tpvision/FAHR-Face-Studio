"""Stage Edge XXS and a reduced GNM Head v4 basis for offline Android builds."""
import json
from hashlib import sha256
from pathlib import Path
import struct
from urllib.request import urlopen

import numpy as np

from gnm_expressions import expression_targets

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "mobile/app/src/main/assets/gnm_edge_xxs.tflite"
CACHE = ROOT / ".gnm-cache/prediction/v4_0/landmarks/head/edge_xxs/model.tflite"
URL = "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/model.tflite"
DIGEST = "3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174"


def cached(path, url, digest):
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
        with urlopen(url, timeout=180) as response:
            data = response.read()
        if sha256(data).hexdigest() != digest:
            raise SystemExit(f"Unexpected checksum for {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def build_head():
    model = cached(ROOT / ".gnm-cache/v4_0/gnm_head.npz",
                   "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_head.npz",
                   "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44")
    meta = cached(CACHE.with_name("metadata.json"), URL.replace("model.tflite", "metadata.json"),
                  "6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2")
    task = json.loads(meta.read_text())["signatures"][0]["tasks"][0]["landmarks"]
    indices = np.asarray(task["landmark_indices"], dtype="<u2")
    with np.load(model) as head:
        vertices = head["template_vertex_positions"].astype("<f4")
        faces = head["triangles"].astype("<u2")
        # Retain leading head, left eye, right eye and lower-face components.
        expression = head["expression_basis"]
        modes = np.concatenate([head["vertex_identity_basis"][:48], expression[:8],
                                expression[100:108], expression[200:220]])
    assert vertices.shape == (17821, 3) and faces.shape == (35324, 3)
    assert indices.shape == (729,) and max(indices) < len(vertices)
    assert np.abs(modes).max() < 0.032767
    coefficients = np.stack([values for _, values in expression_targets()])
    targets = coefficients @ expression.reshape(len(expression), -1)
    assert targets.shape == (6, vertices.size) and np.isfinite(targets).all()
    # Same facial surface groups as the desktop viewer. Other geometry still occludes.
    from gnm.shape import gnm_numpy
    geometry = gnm_numpy.GNM.from_custom_file(str(model))
    regions = [name for name in geometry.vertex_group_names if name.endswith("_region")]
    surface = geometry.vertex_group_indices(*regions, "eye_exteriors", "upper_lip", "lower_lip")
    mask = np.zeros(len(vertices), dtype=np.uint8)
    mask[np.asarray(surface)] = 1
    assert 0 < mask.sum() < len(vertices)
    # Keep Google's per-corner UV seams. The facial skin leaves the left
    # strip empty, so the two overlapping eye tiles can live there.
    from gnm.shape.gnm_udim import UdimTile
    tiles = geometry.triangle_udim_tiles
    # HeadRenderer splits the shaded skin from eyes and teeth at this vertex.
    assert np.array_equal(geometry.vertex_group_mask("skin"), np.arange(len(vertices)) < 12466)
    eyes = (UdimTile.LEFT_EYE_EXTERIOR, UdimTile.RIGHT_EYE_EXTERIOR)
    keep = np.isin(tiles, [UdimTile.SKIN, *eyes]) & mask[faces].any(axis=1)
    uv = geometry.triangle_uvs[keep].astype("<f4")
    assert np.array_equal(geometry.triangles, faces)
    assert uv[tiles[keep] == UdimTile.SKIN, :, 0].min() > .21
    for i, tile in enumerate(eyes):
        uv[tiles[keep] == tile] = uv[tiles[keep] == tile] * .20 + [.005, .25 * i]
    assert np.all((uv >= 0) & (uv <= 1))
    dest = DEST.with_name("gnm_head_v4.bin")
    with dest.open("wb") as out:
        out.write(struct.pack("<4s4I", b"GNM4", len(vertices), len(faces), len(indices), len(modes)))
        indices.tofile(out)
        faces.tofile(out)
        vertices.tofile(out)
        # Interleave basis vectors by vertex, signed micrometres.
        np.rint(modes.transpose(1, 0, 2) * 1e6).astype("<i2").tofile(out)
        targets.astype("<f4").tofile(out)
        mask.tofile(out)
        out.write(struct.pack("<I", int(keep.sum())))
        faces[keep].tofile(out)
        uv.tofile(out)
    print(f"Built {dest.name} ({dest.stat().st_size:,} bytes)")


def main():
    for path in (DEST, CACHE):
        if path.is_file():
            data = path.read_bytes()
            if sha256(data).hexdigest() == DIGEST:
                break
    else:
        with urlopen(URL, timeout=120) as response:
            data = response.read()
        if sha256(data).hexdigest() != DIGEST:
            raise SystemExit("Unexpected Edge XXS checksum. Existing assets unchanged.")
    if not DEST.is_file() or sha256(DEST.read_bytes()).hexdigest() != DIGEST:
        DEST.write_bytes(data)
    print(f"Verified {DEST.name} ({len(data):,} bytes)")
    build_head()


if __name__ == "__main__":
    main()
