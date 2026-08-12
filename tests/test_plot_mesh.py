"""Tests for plot_mesh.MeshViewer. Runs headless (Agg backend) -- exercises
the click/key event handlers directly with synthetic events, no real window
needed. Run: PYTHONPATH=. python3 -m unittest tests.test_plot_mesh -v
"""
import os
import tempfile
import types
import unittest

import matplotlib
matplotlib.use("Agg")

import healpy as hp
import numpy as np

from tests.mesh_fixtures import write_tiny_scrip
from mesh_view import coarse_tile_index, load_mesh_index
from plot_mesh import MeshViewer


class TestMeshViewer(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmpdir.name, "test.nc")
        self.mask = write_tiny_scrip(self.path, nside=32, active_fraction=0.3)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _a_clickable_tile_center(self, viewer):
        """Center lon/lat of the first tile the fixture guarantees has
        cells -- avoids hardcoding a lon/lat guess."""
        tile_id = viewer.tile_ids[0]
        lon, lat = hp.pix2ang(viewer.coarse_nside, int(tile_id), nest=True,
                               lonlat=True)
        lon = (lon + 180.0) % 360.0 - 180.0
        return lon, lat

    def test_starts_in_overview_with_nonempty_tiles(self):
        viewer = MeshViewer(self.path, coarse_nside=4)
        self.assertEqual(viewer.state, "overview")
        self.assertGreater(len(viewer.tile_ids), 0)
        # design doc requires non-empty tiles to be visibly shaded, not just
        # outlined, so it's obvious at a glance which ones have cells
        self.assertTrue(
            any(type(c).__name__ == "PolyCollection"
                for c in viewer.ax.collections),
            "overview should shade non-empty tiles, not just outline them")

    def test_coarse_nside_finer_than_mesh_raises(self):
        # Guard against a silently-blank overview: coarse_tile_index()'s k
        # exponent goes negative when coarse_nside > mesh_nside, returning
        # zero tiles rather than erroring. The fixture mesh is nside=32.
        with self.assertRaises(ValueError) as ctx:
            MeshViewer(self.path, coarse_nside=64)
        self.assertIn("--coarse-nside", str(ctx.exception))

    def test_click_on_tile_zooms_in(self):
        viewer = MeshViewer(self.path, coarse_nside=4)
        lon, lat = self._a_clickable_tile_center(viewer)

        event = types.SimpleNamespace(inaxes=viewer.ax, xdata=lon, ydata=lat)
        viewer.on_click(event)

        self.assertEqual(viewer.state, "zoom")

    def test_click_outside_any_tile_stays_in_overview(self):
        # Dedicated sparse fixture instead of the shared dense one: with
        # active_fraction=0.3 over 64 children/tile (nside=32 -> coarse
        # nside=4), the expected empty-children probability per tile is
        # 0.7**64 ~= 1e-10, so "find an empty tile" isn't reliably true
        # against that fixture. Here only pixels 0-4 are active, and at
        # coarse_nside=4 (k=6, 64 children/tile) those all fall in coarse
        # tile 0 -- every other tile, e.g. tile 1, is guaranteed empty.
        from healpix_utils import write_scrip
        path = os.path.join(self.tmpdir.name, "sparse.nc")
        mesh_nside = 32
        mask = np.zeros(hp.nside2npix(mesh_nside), dtype=bool)
        mask[:5] = True
        write_scrip(mesh_nside, mask, path, compress=False)

        viewer = MeshViewer(path, coarse_nside=4)
        self.assertTrue(np.array_equal(viewer.tile_ids, [0]))

        lon, lat = hp.pix2ang(4, 1, nest=True, lonlat=True)  # tile 1: empty
        lon = (lon + 180.0) % 360.0 - 180.0
        event = types.SimpleNamespace(inaxes=viewer.ax, xdata=lon, ydata=lat)
        viewer.on_click(event)

        self.assertEqual(viewer.state, "overview")

    def test_b_key_returns_to_overview_from_zoom(self):
        viewer = MeshViewer(self.path, coarse_nside=4)
        lon, lat = self._a_clickable_tile_center(viewer)
        viewer.on_click(types.SimpleNamespace(inaxes=viewer.ax, xdata=lon,
                                               ydata=lat))
        self.assertEqual(viewer.state, "zoom")

        viewer.on_key(types.SimpleNamespace(key="b"))
        self.assertEqual(viewer.state, "overview")

    def test_huge_tile_falls_back_to_scatter(self):
        viewer = MeshViewer(self.path, coarse_nside=4, max_fill_cells=1)
        lon, lat = self._a_clickable_tile_center(viewer)

        viewer.on_click(types.SimpleNamespace(inaxes=viewer.ax, xdata=lon,
                                               ydata=lat))

        self.assertEqual(viewer.state, "zoom")
        collections = viewer.ax.collections
        self.assertTrue(any(type(c).__name__ == "PathCollection"
                             for c in collections),
                         "expected a scatter (PathCollection), not a filled "
                         "PolyCollection, when over max_fill_cells")


if __name__ == "__main__":
    unittest.main()
