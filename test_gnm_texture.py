"""Small synthetic UV tests, independent of the GNM weights."""
import base64
import unittest

import cv2
import numpy as np

from gnm_texture import bake, raster


class HeadTextureTests(unittest.TestCase):
    def test_raster_skips_degenerate_and_clips_outside(self):
        points = np.array([[[-1, -1], [3, -1], [-1, 3]], [[0, 0]]*3], dtype=float)
        pixels, ids, weights = next(raster(points))
        self.assertEqual(len(pixels), 6)
        self.assertTrue((ids == 0).all())
        np.testing.assert_allclose(weights.sum(1), 1)

    def test_shared_atlas_uses_all_views_and_excludes_occluded_skin(self):
        # Clockwise in camera coordinates, outward normal toward the lens.
        points = np.array([[-.25, -.25, 1], [-.25, .25, 1], [.25, -.25, 1]], np.float32)
        vertices = np.vstack((points, points*1.1))
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        camera = np.array([[50, 0, 32], [0, 50, 32], [0, 0, 1]])
        uv = np.array([[[.3, .3], [.3, .4], [.4, .3]], [[.6, .6], [.6, .7], [.7, .6]]])
        photos = [np.full((64, 64, 3), color, np.uint8) for color in np.eye(3)*240]
        for n in (1, 2, 3):
            result = bake(photos[:n], [vertices]*n, [camera]*n, faces,
                          np.ones(6), faces, uv)
            encoded = base64.b64decode(result["png"].split(",")[1])
            bgra = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(bgra.shape, (1024, 1024, 4))
            self.assertEqual(bgra[635, 635, 3], 0)
            self.assertEqual(bgra[330, 330, 3], 255)
            expected = np.average([p[0, 0] for p in photos[:n]], axis=0, weights=[2]+[1]*(n-1))
            np.testing.assert_allclose(bgra[330, 330, :3][::-1], expected, atol=1)

    def test_high_matches_side_exposure_on_overlapping_skin(self):
        vertices = np.tile(np.array([[-.1, -.1, 1], [-.1, .1, 1], [.1, -.1, 1]], np.float32), (24, 1))
        triangles = np.arange(len(vertices)).reshape(-1, 3)
        camera = np.array([[50, 0, 32], [0, 50, 32], [0, 0, 1]])
        photos = [np.full((64, 64, 3), c, np.uint8) for c in ((120, 140, 160), (110, 150, 145))]
        uv = np.array([[[.3, .3], [.3, .4], [.4, .3]]])
        result = bake(photos, [vertices]*2, [camera]*2, triangles, np.ones(len(vertices)),
                      triangles[:1], uv, high=True)
        encoded = base64.b64decode(result["png"].split(",")[1])
        bgra = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)
        self.assertEqual(bgra.shape, (2048, 2048, 4))
        np.testing.assert_allclose(bgra[660, 660], [160, 140, 120, 255], atol=1)


if __name__ == "__main__":
    unittest.main()
