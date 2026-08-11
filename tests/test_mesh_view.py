"""Tests for mesh_view.py -- pure logic behind plot_mesh.py, no display
needed. Run: PYTHONPATH=. python3 -m unittest tests.test_mesh_view -v
"""
import os
import tempfile
import unittest

import numpy as np

from tests.mesh_fixtures import write_tiny_scrip
from mesh_view import load_mesh_index, coarse_tile_index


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


class TestCoarseTileIndex(unittest.TestCase):

    def test_bins_fine_ids_into_coarse_tiles(self):
        # mesh_nside=8, coarse_nside=2 -> k = 2*(3-1) = 4, 16 fine cells per
        # coarse tile. Coarse tile 0 covers fine ids [0, 16); tile 3 covers
        # [48, 64); tile 5 covers [80, 96).
        healpix_id = np.array([2, 5, 48, 50, 51, 90], dtype=np.int64)

        tile_ids, row_start, row_end = coarse_tile_index(
            healpix_id, mesh_nside=8, coarse_nside=2)

        self.assertTrue(np.array_equal(tile_ids, [0, 3, 5]))
        self.assertTrue(np.array_equal(row_start, [0, 2, 5]))
        self.assertTrue(np.array_equal(row_end, [2, 5, 6]))
        # row ranges must slice out exactly that tile's ids
        self.assertTrue(np.array_equal(healpix_id[0:2], [2, 5]))
        self.assertTrue(np.array_equal(healpix_id[2:5], [48, 50, 51]))
        self.assertTrue(np.array_equal(healpix_id[5:6], [90]))

    def test_empty_tiles_excluded(self):
        healpix_id = np.array([2], dtype=np.int64)
        tile_ids, row_start, row_end = coarse_tile_index(
            healpix_id, mesh_nside=8, coarse_nside=2)
        self.assertEqual(len(tile_ids), 1)
        self.assertEqual(tile_ids[0], 0)


if __name__ == "__main__":
    unittest.main()
