"""Run one optional GNM job in an isolated interpreter. Release RAM on exit."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from gnm.prediction.models import catalog
from gnm.prediction.predictors.core.rectangle import Rectangle
from gnm.shape import gnm_numpy

HEAD = dict(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)


def expression_offsets(head, pose, vertices):
    from gnm_expressions import expression_targets

    offsets = {}
    for label, coefficients in expression_targets():
        target = head(expression=coefficients, **pose)
        # Signed micrometres keep the JSON small while retaining subpixel detail.
        offsets[label] = np.rint((target - vertices) * 1e6).astype(np.int32).ravel().tolist()
    return offsets


def predict(mode, image, bbox, sides=(), high=False):
    box = Rectangle(top_left=bbox[:2], size=bbox[2:])
    if mode == "landmarks":
        from gnm.prediction.predictors.landmarks import LandmarkModel

        preset = catalog.LandmarkModelPreset.VIT_LARGE if high else catalog.LandmarkModelPreset.EDGE_XXS
        model = LandmarkModel.from_remote(**HEAD, preset=preset)
        result = model.predict_from_image(image, roi=model.roi_from_box(box), refinement_steps=2 if high else 0)
        points = result.image_coordinates[0]
        if points.shape != (729, 2):
            raise ValueError("Unexpected landmark shape")
        return {"points": points.tolist()}

    import cv2
    from gnm_fit import fit
    from gnm_uv import facial_layout

    photos = [image, *sides]
    boxes = [bbox] + [side_box(photo, i) for i, photo in enumerate(sides, 2)]
    # The fitter requires equal frame sizes. Letterbox without stretching and
    # undo this transform on the fitted cameras before sampling original pixels.
    frames, transforms, mapped = [], [], []
    for photo, (x, y, w, h) in zip(photos, boxes):
        height, width = photo.shape[:2]
        scale = 1024 / max(height, width)
        dx, dy = (1024 - scale*width)/2, (1024 - scale*height)/2
        transform = np.array([[scale, 0, dx], [0, scale, dy], [0, 0, 1]])
        frames.append(cv2.warpAffine(photo, transform[:2], (1024, 1024)))
        mapped.append([scale*x+dx, scale*y+dy, scale*w, scale*h])
        transforms.append(transform)

    head, fitted = fit(frames, mapped, HEAD, high=high)
    mask, faces, uv = facial_layout(head)
    meshes, cameras = [], []
    for i, transform in enumerate(transforms):
        pose = dict(identity=np.asarray(fitted.gnm.identity.value)[0, 0, 0],
                    rotations=np.asarray(fitted.gnm.rotations.value)[0, i, 0],
                    translation=np.asarray(fitted.gnm.translation.value)[0, i, 0])
        vertices = np.asarray(head(expression=np.asarray(fitted.gnm.expression.value)[0, i, 0], **pose))
        if i == 0:
            offsets = expression_offsets(head, pose, vertices)
        fx, fy = np.asarray(fitted.camera.focal_length.value)[0, i, 0]
        cx, cy = np.asarray(fitted.camera.principal_point.value)[0, i, 0]
        cameras.append(np.linalg.inv(transform) @ [[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        meshes.append(vertices)
    from gnm_texture import bake
    return {"vertices": meshes[0].ravel().tolist(), "camera": cameras[0].tolist(),
            "enamel": head.vertex_group_indices("teeth", "scleras").tolist(),
            "face_vertices": np.flatnonzero(mask).tolist(), "offsets": offsets,
            "triangles": np.asarray(head.triangles).ravel().tolist(),
            "texture": bake(photos, meshes, cameras, head.triangles, mask, faces, uv, high=high)}


class PhotoError(ValueError):
    pass


def side_box(photo, number):
    from face_pipeline import detect_and_align_faces
    detections = detect_and_align_faces(Image.fromarray(photo))
    if len(detections) != 1 or detections[0].get("is_fallback"):
        raise PhotoError(f"Photo {number} needs one visible face. Try a smaller head turn.")
    return detections[0]["bbox"]


def read_photo(source, number):
    try:
        with Image.open(source) as photo:
            if photo.width * photo.height > 50_000_000:
                raise PhotoError(f"Photo {number} exceeds 50 megapixels.")
            if max(photo.size) >= 32767:
                raise PhotoError(f"Photo {number} is too wide or tall. Try a smaller image.")
            oriented = ImageOps.exif_transpose(photo)
            if number > 1:
                oriented.thumbnail((2048, 2048))
            return np.asarray(oriented.convert("RGB"))
    except (OSError, Image.DecompressionBombError) as error:
        raise PhotoError(f"Cannot read photo {number}. Try a JPEG or PNG.") from error


if __name__ == "__main__":
    mode, source, output, box, *extras = sys.argv[1:]
    try:
        photos = [read_photo(path, i) for i, path in enumerate([source, *extras], 1)]
        data = predict(mode, photos[0], json.loads(box), photos[1:], high=os.getenv("GNM_QUALITY") == "high")
    except PhotoError as error:
        Path(output).write_text(str(error))
        sys.exit(2)
    Path(output).write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
