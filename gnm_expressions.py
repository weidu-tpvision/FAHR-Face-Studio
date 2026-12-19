"""Shared semantic targets in the order used by the native Android asset."""
import numpy as np


def expression_targets():
    from gnm.shape import gnm_numpy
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
    for label, category in controls.items():
        # Average a fixed set of latent samples for repeatable expression targets.
        samples = sampler.sample_expression(category, 32, rng=np.random.default_rng(42))
        yield label, samples.mean(axis=0)
