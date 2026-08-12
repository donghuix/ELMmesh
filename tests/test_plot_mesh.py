"""Tests for plot_mesh.MeshViewer. Runs headless (Agg backend) -- mostly
exercises the click/key event handlers directly with synthetic events, no
real window needed. TestMainWiring is the exception: it drives the REAL
canvas dispatch path, because handlers that work when called directly can
still be dead in a real window (see its docstring).
Run: PYTHONPATH=. python3 -m unittest tests.test_plot_mesh -v
"""
import gc
import os
import sys
import tempfile
import types
import unittest
import weakref
from unittest import mock

import matplotlib
matplotlib.use("Agg")

import healpy as hp
import numpy as np
from matplotlib.backend_bases import MouseEvent, MouseButton

import plot_mesh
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


class TestCoastlineOverlay(unittest.TestCase):
    """Both views draw a coastline for geographic reference."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmpdir.name, "test.nc")
        write_tiny_scrip(self.path, nside=32, active_fraction=0.3)

    def tearDown(self):
        self.tmpdir.cleanup()

    @staticmethod
    def _coastline_lines(ax):
        # The coastline is one Line2D carrying every segment, NaN-separated.
        # The overview's tile outlines are drawn the same way, so identify the
        # coastline by its own color rather than by counting lines.
        return [ln for ln in ax.lines
                if ln.get_color() == plot_mesh.COASTLINE_COLOR]

    def test_overview_draws_coastline(self):
        viewer = MeshViewer(self.path, coarse_nside=4)
        self.assertEqual(len(self._coastline_lines(viewer.ax)), 1)

    def test_zoom_draws_coastline(self):
        viewer = MeshViewer(self.path, coarse_nside=4)
        viewer.draw_zoom(int(viewer.tile_ids[0]), 0)
        self.assertEqual(len(self._coastline_lines(viewer.ax)), 1)

    def test_coastline_redrawn_after_zoom_and_back(self):
        # ax.clear() wipes every artist, so each redraw must re-add it;
        # a coastline drawn only once in __init__ would vanish here.
        viewer = MeshViewer(self.path, coarse_nside=4)
        viewer.draw_zoom(int(viewer.tile_ids[0]), 0)
        viewer.draw_overview()
        self.assertEqual(len(self._coastline_lines(viewer.ax)), 1)

    def test_missing_coastline_data_is_not_fatal(self):
        # The coastline is a reference layer, not the subject: if the Natural
        # Earth download is unavailable (no data/ dir and no network) the
        # viewer must still show the mesh rather than refuse to open.
        with mock.patch.object(plot_mesh, "read_shp",
                                side_effect=RuntimeError("no network")):
            viewer = MeshViewer(self.path, coarse_nside=4)
        self.assertIsNone(viewer.coastline)
        self.assertEqual(self._coastline_lines(viewer.ax), [])
        self.assertEqual(viewer.state, "overview")
        viewer.draw_zoom(int(viewer.tile_ids[0]), 0)   # must not raise
        self.assertEqual(viewer.state, "zoom")


class TestZoomTileBoundary(unittest.TestCase):
    """The zoomed view frames the tile it is showing."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmpdir.name, "test.nc")
        write_tiny_scrip(self.path, nside=32, active_fraction=0.3)

    def tearDown(self):
        self.tmpdir.cleanup()

    @staticmethod
    def _edge_lines(ax):
        return [ln for ln in ax.lines
                if ln.get_color() == plot_mesh.TILE_EDGE_COLOR]

    def test_zoom_draws_the_tile_boundary(self):
        viewer = MeshViewer(self.path, coarse_nside=4)
        viewer.draw_zoom(int(viewer.tile_ids[0]), 0)
        self.assertEqual(len(self._edge_lines(viewer.ax)), 1)

    def test_boundary_matches_the_axis_limits(self):
        # The frame must enclose exactly what the view shows: limits are
        # derived from the same outline that gets drawn, so a future change
        # to one can't silently drift from the other.
        viewer = MeshViewer(self.path, coarse_nside=4)
        viewer.draw_zoom(int(viewer.tile_ids[0]), 0)

        line = self._edge_lines(viewer.ax)[0]
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        x0, x1 = viewer.ax.get_xlim()
        y0, y1 = viewer.ax.get_ylim()

        self.assertGreaterEqual(np.nanmin(x), x0)
        self.assertLessEqual(np.nanmax(x), x1)
        self.assertGreaterEqual(np.nanmin(y), y0)
        self.assertLessEqual(np.nanmax(y), y1)

    def test_boundary_redrawn_after_going_back_and_zooming_again(self):
        viewer = MeshViewer(self.path, coarse_nside=4)
        viewer.draw_zoom(int(viewer.tile_ids[0]), 0)
        viewer.draw_overview()
        viewer.draw_zoom(int(viewer.tile_ids[0]), 0)
        self.assertEqual(len(self._edge_lines(viewer.ax)), 1)


class TestMainWiring(unittest.TestCase):
    """main() must leave a viewer whose handlers actually fire.

    Every other test in this file calls `viewer.on_click(...)` directly while
    holding `viewer` in a local, which keeps it alive and skips the canvas
    entirely. That combination hid a real bug: main() built the MeshViewer
    without binding it to a name, and matplotlib's CallbackRegistry stores
    bound methods as weak references (WeakMethod), so the instance was
    garbage collected the moment the statement finished and both handlers
    were silently dropped. The figure survived -- pyplot's Gcf registry holds
    figures strongly -- so a window appeared, drew correctly, and ignored
    every click.

    This test therefore does the two things the others don't: it runs main()
    itself, and it dispatches through the real canvas event path.
    """

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmpdir.name, "test.nc")
        write_tiny_scrip(self.path, nside=32, active_fraction=0.3)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_click_during_show_zooms(self):
        # Timing matters: a real user clicks WHILE plt.show() is blocking, so
        # the click is dispatched from inside a stubbed show(). Checking after
        # main() returns would prove nothing -- show() has ended by then and
        # the viewer may be collected legitimately.
        seen = {}
        real_init = plot_mesh.MeshViewer.__init__

        def spy(viewer_self, *args, **kwargs):
            # Record the figure/axes but never the viewer itself: holding a
            # reference here would keep it alive and mask the bug under test.
            real_init(viewer_self, *args, **kwargs)
            seen["fig"] = viewer_self.fig
            seen["ax"] = viewer_self.ax
            seen["coarse_nside"] = viewer_self.coarse_nside
            seen["tile"] = int(viewer_self.tile_ids[0])
            seen["ref"] = weakref.ref(viewer_self)

        def fake_show():
            gc.collect()                      # force the bug to bite if present
            seen["alive_during_show"] = seen["ref"]() is not None
            ax = seen["ax"]
            seen["title_before"] = ax.get_title()
            lon, lat = hp.pix2ang(seen["coarse_nside"], seen["tile"],
                                   nest=True, lonlat=True)
            lon = (lon + 180.0) % 360.0 - 180.0
            x, y = ax.transData.transform((lon, lat))
            MouseEvent("button_press_event", seen["fig"].canvas, x, y,
                        button=MouseButton.LEFT)._process()
            seen["title_after"] = ax.get_title()

        argv = ["plot_mesh.py", self.path, "--coarse-nside", "4"]
        with mock.patch.object(plot_mesh.MeshViewer, "__init__", spy), \
             mock.patch.object(plot_mesh.plt, "show", fake_show), \
             mock.patch.object(sys, "argv", argv):
            plot_mesh.main()

        self.assertTrue(
            seen["alive_during_show"],
            "the MeshViewer was garbage collected while the window was still "
            "up; matplotlib holds its handlers weakly, so the window would "
            "ignore all input")
        self.assertNotEqual(
            seen["title_after"], seen["title_before"],
            "a real click dispatched through the canvas did not zoom; the "
            "click handler is not connected to a live viewer")


if __name__ == "__main__":
    unittest.main()
