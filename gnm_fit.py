"""Google GNM Prediction fitting for a single identity in one to three photos."""
import numpy as np
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import bounding_box, collection, first_order_fitter, forward, parameters
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import (
    gmr, image_io, intrinsics, landmarks, landmark_weights, pipeline, pnp_initializer,
)
from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
from gnm.prediction.models import catalog
from gnm.prediction.predictors.gmr import GMRModel
from gnm.prediction.predictors.landmarks import LandmarkModel
from gnm.shape import gnm_jax, gnm_numpy


def fit(images, boxes, spec):
    count = len(images)
    if not 1 <= count <= 3 or len(boxes) != count:
        raise ValueError("Expected one to three photos with matching boxes")
    head = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, **spec)
    jax_head = gnm_jax.GNM.from_gnm(head)
    multi = count > 1
    kind = scenario.Scenario.SINGLE_PERSON_IMAGES if multi else scenario.Scenario.SINGLE_PERSON_IMAGE
    builder = collection_builder.CollectionBuilder.from_scenario(
        kind, gnm_np=head, image_processor=image_io.ImageProcessor.from_images(images))
    glr = LandmarkModel.from_remote(**spec, preset=catalog.LandmarkModelPreset.EDGE_XXS)
    regressor = GMRModel.from_remote(**spec, preset=catalog.GMRModelPreset.VIT_LARGE,
                                    signature="inference_with_camera_to_image")
    fitter = first_order_fitter.FirstOrderFitter(
        stages=presets.same_person_preset() if multi else presets.single_image_preset(),
        forward_fn=lambda parameters, collection: forward.landmark_fitting_forward(
            gnm_jnp=jax_head, parameters=parameters, collection=collection),
        losses=face_losses.build_face_loss(gnm_np=head))
    stages = pipeline.ProcessorPipeline(processors=(
        builder.processors[0],
        landmarks.DenseLandmarksProcessor(model=glr, refinement_steps=0),
        *builder.processors[1:],
        landmark_weights.OutOfFrameWeightsProcessor(),
        intrinsics.IntrinsicsFromImageSizeProcessor(),
        gmr.GMRProcessor(model=regressor, gnm_np=head),
        pnp_initializer.GNMPnPInitializer(gnm_np=head),
        fitter,
    ))
    xyxy = np.array(boxes, dtype=np.float32)
    xyxy[:, 2:] += xyxy[:, :2]
    _, fitted = stages.process(collection.Collection(boxes=bounding_box.BoundingBox.create(xyxy)),
                               parameters.FittingParameters())
    return head, fitted
