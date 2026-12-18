"""Run one optional GNM job in an isolated interpreter. Release RAM on exit."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from gnm.prediction.models import catalog
from gnm.prediction.predictors.core.rectangle import Rectangle
from gnm.shape import gnm_numpy

HEAD = dict(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)


def expression_offsets(head, pose, vertices):
    from gnm.shape.semantic_sampler import Expression, ExpressionSampler

    # Google ships the decoder as v3. Full-head v4 shares its expression basis.
    sampler = ExpressionSampler.from_local(gnm_numpy.GNMMajorVersion.V3)
    controls = {
        "Smile": Expression.SMILE_WIDE,
        "Surprise": Expression.SURPRISE,
        "Pucker": Expression.PUCKER,
        "Frown": Expression.CORNERS_DOWN,
        "Left wink": Expression.WINK_LEFT,
        "Right wink": Expression.WINK_RIGHT,
    }
    offsets = {}
    for label, category in controls.items():
        # Average a fixed set of latent samples for repeatable expression targets.
        samples = sampler.sample_expression(category, 32, rng=np.random.default_rng(42))
        target = head(expression=samples.mean(axis=0), **pose)
        # Signed micrometres keep the JSON small while retaining subpixel detail.
        offsets[label] = np.rint((target - vertices) * 1e6).astype(np.int32).ravel().tolist()
    return offsets


def predict(mode, image, bbox):
    box = Rectangle(top_left=bbox[:2], size=bbox[2:])
    if mode == "landmarks":
        from gnm.prediction.predictors.landmarks import LandmarkModel

        model = LandmarkModel.from_remote(**HEAD, preset=catalog.LandmarkModelPreset.EDGE_XXS)
        result = model.predict_from_image(image, roi=model.roi_from_box(box))
        points = result.image_coordinates[0]
        if points.shape != (729, 2):
            raise ValueError("Unexpected landmark shape")
        return {"points": points.tolist()}

    from gnm.prediction.predictors.gmr import GMRModel
    from gnm.prediction.predictors.core.camera import PinholeIntrinsics

    model = GMRModel.from_remote(**HEAD, preset=catalog.GMRModelPreset.VIT_LARGE,
                                 signature="inference_with_camera_to_image")
    camera = PinholeIntrinsics.from_image_sizes([(image.shape[1], image.shape[0])])
    roi = model.roi_from_box(box)
    params = model.predict_from_rois([image], [roi], camera_to_image=camera.crop([roi]))
    head = gnm_numpy.GNM.from_remote(**HEAD)
    pose = dict(identity=params.identity[0], rotations=params.rotations[0],
                translation=params.translation[0])
    vertices = head(expression=params.expression[0], **pose)
    regions = [name for name in head.vertex_group_names if name.endswith("_region")]
    surface = head.vertex_group_indices(*regions, "eye_exteriors", "upper_lip", "lower_lip")
    return {"vertices": np.asarray(vertices).reshape(-1).tolist(),
            "camera": camera.camera_to_image[0].tolist(),
            "face_vertices": surface.tolist(),
            "offsets": expression_offsets(head, pose, vertices),
            "triangles": np.asarray(head.triangles).reshape(-1).tolist()}


if __name__ == "__main__":
    mode, source, output, box = sys.argv[1:]
    with Image.open(source) as photo:
        rgb = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
    data = predict(mode, rgb, json.loads(box))
    Path(output).write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
