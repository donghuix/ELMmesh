"""Tests for mesh_view.py -- pure logic behind plot_mesh.py, no display
needed. Run: PYTHONPATH=. python3 -m unittest tests.test_mesh_view -v
"""
import os
import tempfile
import unittest

import numpy as np
import healpy as hp
import netCDF4 as nc

from tests.mesh_fixtures import write_tiny_scrip
from mesh_view import load_mesh_index, coarse_tile_index, unwrap_cell_lon, cell_polygons, coarse_tile_outline_lines, read_cell_corners, read_cell_centers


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
            with nc.Dataset(path, "a") as ds:
                del ds.nside

            with self.assertRaises(ValueError) as ctx:
                load_mesh_index(path)
            self.assertIn("--nside", str(ctx.exception))

    def test_nside_override_bypasses_missing_attribute(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.nc")
            write_tiny_scrip(path, nside=8)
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


class TestUnwrapCellLon(unittest.TestCase):

    def test_leaves_normal_cell_unchanged(self):
        corner_lon = np.array([[10.0, 11.0, 11.0, 10.0]])
        corner_lat = np.array([[0.0, 0.0, 1.0, 1.0]])
        out = unwrap_cell_lon(corner_lon, corner_lat)
        np.testing.assert_allclose(out, corner_lon)

    def test_unwraps_antimeridian_straddling_cell(self):
        # a cell whose corners are actually contiguous around +/-180
        corner_lon = np.array([[179.0, -179.0, -179.0, 179.0]])
        corner_lat = np.array([[0.0, 0.0, 1.0, 1.0]])
        out = unwrap_cell_lon(corner_lon, corner_lat)
        # after unwrapping, max-min span should shrink from ~358 to ~2
        self.assertLess(out.max() - out.min(), 10.0)

    def test_every_real_healpix_cell_stays_local(self):
        # The whole point of unwrapping: no cell may look like it spans the
        # map. Runs over EVERY cell of a real nside=16 mesh (3072 cells,
        # including the 8 that touch a pole, where healpy assigns the polar
        # corner an arbitrary longitude). A polar HEALPix cell legitimately
        # covers a 90 deg longitude wedge converging at the pole, so 90 deg
        # is the true maximum -- anything wider is an unwrapping artifact.
        from healpix_utils import cell_vertices
        lon, lat = cell_vertices(16, nest=True, lonlat=True)

        out = unwrap_cell_lon(lon, lat)

        span = out.max(axis=1) - out.min(axis=1)
        self.assertLessEqual(
            span.max(), 90.0 + 1e-6,
            f"cell {int(np.argmax(span))} spans {span.max():.1f} deg after "
            "unwrapping; a HEALPix cell never exceeds a 90 deg wedge")


class TestCellPolygons(unittest.TestCase):

    def test_returns_one_4x2_array_per_cell(self):
        corner_lon = np.array([[10.0, 11.0, 11.0, 10.0],
                                [20.0, 21.0, 21.0, 20.0]])
        corner_lat = np.array([[0.0, 0.0, 1.0, 1.0],
                                [5.0, 5.0, 6.0, 6.0]])
        polys = cell_polygons(corner_lon, corner_lat)
        self.assertEqual(len(polys), 2)
        for p in polys:
            self.assertEqual(p.shape, (4, 2))
        np.testing.assert_allclose(polys[0][:, 0], corner_lon[0])
        np.testing.assert_allclose(polys[0][:, 1], corner_lat[0])


class TestCoarseTileOutlineLines(unittest.TestCase):

    def test_one_closed_nan_separated_polygon_per_tile(self):
        nside = 8
        tile_ids = np.array([5, 100])
        x, y = coarse_tile_outline_lines(nside, tile_ids)

        # 4 corners + repeated first corner + 1 NaN, per tile
        self.assertEqual(len(x), 6 * len(tile_ids))
        self.assertEqual(len(y), len(x))
        self.assertTrue(np.isnan(x[5]) and np.isnan(y[5]))
        self.assertTrue(np.isnan(x[11]) and np.isnan(y[11]))
        # first and 5th (repeated) point of each polygon must match
        self.assertEqual(x[0], x[4])
        self.assertEqual(y[0], y[4])

    def test_no_tile_of_a_real_mesh_spans_the_map(self):
        # Sweeps EVERY tile rather than guessing one by longitude: at
        # nside=16, 63 tiles genuinely straddle the +/-180 seam (raw span
        # ~350 deg) and 8 touch a pole. A HEALPix tile never legitimately
        # exceeds a 90 deg wedge, so anything wider is an unwrapping bug.
        nside = 16
        tile_ids = np.arange(hp.nside2npix(nside))

        x, y = coarse_tile_outline_lines(nside, tile_ids)

        # 6 points per tile: 4 corners + repeat of the first + a NaN break
        per_tile = x.reshape(len(tile_ids), 6)[:, :5]
        span = np.nanmax(per_tile, axis=1) - np.nanmin(per_tile, axis=1)
        self.assertLessEqual(
            span.max(), 90.0 + 1e-6,
            f"tile {int(np.argmax(span))} spans {span.max():.1f} deg; a "
            "HEALPix tile never exceeds a 90 deg wedge")

    def test_uses_minus180_to_180_convention(self):
        # healpy returns longitude in [0, 360); the overview axes are
        # xlim(-180, 180), so without normalizing, ~half of all tiles draw
        # off-screen (measured: 49% at nside=16 -- half the world blank).
        nside = 16
        tile_ids = np.arange(hp.nside2npix(nside))

        x, _ = coarse_tile_outline_lines(nside, tile_ids)

        centers = np.nanmean(x.reshape(len(tile_ids), 6)[:, :4], axis=1)
        self.assertLessEqual(centers.max(), 180.0,
                              "tile centers must be in [-180, 180], not "
                              "healpy's raw [0, 360)")
        self.assertGreaterEqual(centers.min(), -180.0)


class TestReadCellSlices(unittest.TestCase):

    def test_corners_match_a_direct_full_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.nc")
            write_tiny_scrip(path, nside=8)

            with nc.Dataset(path) as ds:
                full_lon = np.asarray(ds.variables["grid_corner_lon"][:])
                full_lat = np.asarray(ds.variables["grid_corner_lat"][:])

            lon, lat = read_cell_corners(path, 2, 5)
            np.testing.assert_allclose(lon, full_lon[2:5])
            np.testing.assert_allclose(lat, full_lat[2:5])

    def test_centers_match_a_direct_full_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.nc")
            write_tiny_scrip(path, nside=8)

            with nc.Dataset(path) as ds:
                full_lon = np.asarray(ds.variables["grid_center_lon"][:])
                full_lat = np.asarray(ds.variables["grid_center_lat"][:])

            lon, lat = read_cell_centers(path, 2, 5)
            np.testing.assert_allclose(lon, full_lon[2:5])
            np.testing.assert_allclose(lat, full_lat[2:5])


if __name__ == "__main__":
    unittest.main()
