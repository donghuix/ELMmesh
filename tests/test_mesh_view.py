"""Tests for mesh_view.py -- pure logic behind plot_mesh.py, no display
needed. Run: PYTHONPATH=. python3 -m unittest tests.test_mesh_view -v
"""
import os
import tempfile
import unittest

import numpy as np

from tests.mesh_fixtures import write_tiny_scrip
from mesh_view import load_mesh_index


class TestLoadMeshIndex(unittest.TestCase):

    def test_reads_nside_and_healpix_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.nc")
            mask = write_tiny_scrip(path, nside=8)

            mesh_nside, healpix_id = load_mesh_index(path)

            self.assertEqual(mesh_nside, 8)
            self.assertTrue(np.array_equal(healpix_id, np.flatnonzero(mask)))
            # write_scrip's invariant mesh_view.py relies on:
            self.assertTrue(np.all(np.diff(healpix_id) > 0),
                             "healpix_id must be strictly ascending")

    def test_missing_nside_attribute_raises_with_override_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.nc")
            write_tiny_scrip(path, nside=8)
            # simulate a file written before the Task 1 fix
            import netCDF4 as nc
            with nc.Dataset(path, "a") as ds:
                del ds.nside

            with self.assertRaises(ValueError) as ctx:
                load_mesh_index(path)
            self.assertIn("--nside", str(ctx.exception))

    def test_nside_override_bypasses_missing_attribute(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.nc")
            write_tiny_scrip(path, nside=8)
            import netCDF4 as nc
            with nc.Dataset(path, "a") as ds:
                del ds.nside

            mesh_nside, _ = load_mesh_index(path, nside_override=16)
            self.assertEqual(mesh_nside, 16)


if __name__ == "__main__":
    unittest.main()
