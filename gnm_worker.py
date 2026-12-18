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

    model = GMRModel.from_remote(**HEAD, preset=catalog.GMRModelPreset.VIT_LARGE)
    params = model.predict_from_rois([image], [model.roi_from_box(box)])
    head = gnm_numpy.GNM.from_remote(**HEAD)
    vertices = head(identity=params.identity[0], expression=params.expression[0],
                    rotations=params.rotations[0], translation=params.translation[0])
    return {"vertices": np.asarray(vertices).reshape(-1).tolist(),
            "triangles": np.asarray(head.triangles).reshape(-1).tolist()}


if __name__ == "__main__":
    mode, source, output, box = sys.argv[1:]
    with Image.open(source) as photo:
        rgb = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
    data = predict(mode, rgb, json.loads(box))
    Path(output).write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
