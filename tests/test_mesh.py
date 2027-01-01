import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from examples.depth_to_stl import depth_to_mesh_lithophane, depth_to_mesh_relief


class MeshTests(unittest.TestCase):
    def test_relief_dimensions_and_outward_faces(self):
        mesh = depth_to_mesh_relief(np.zeros((2, 4)), width_mm=100)
        np.testing.assert_allclose(mesh.extents, [100, 50, 2])
        self.assertTrue(mesh.is_volume)
        self.assertAlmostEqual(mesh.volume, 10000)

    def test_subsampling_preserves_aspect_ratio_and_last_corner(self):
        depth = np.zeros((5, 10))
        depth[-1, -1] = 1
        mesh = depth_to_mesh_relief(depth, width_mm=80, max_vertices=4)
        np.testing.assert_allclose(mesh.extents, [80, 40, 7])
        self.assertTrue(mesh.is_volume)

    def test_uniform_lithophanes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            for gray, thickness in [(255, 0.8), (0, 3.2)]:
                with self.subTest(gray=gray), np.errstate(invalid="raise"):
                    Image.new("L", (4, 2), gray).save(path)
                    mesh = depth_to_mesh_lithophane(str(path), width_mm=40)
                    np.testing.assert_allclose(mesh.extents, [40, 20, thickness])
                    self.assertTrue(mesh.is_volume)
