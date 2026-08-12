"""Tests for healpix_utils.draw_coastline()'s segment-cutting behaviour.

Run: PYTHONPATH=. python3 -m unittest tests.test_draw_coastline -v
"""
import unittest

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from healpix_utils import draw_coastline, read_shp


class TestDrawCoastlineJumpCutting(unittest.TestCase):
    """`max_jump_deg` gives an absolute cut threshold for unprojected axes.

    The default heuristic cuts anything longer than `jump_factor` x the
    MEDIAN segment, which is meaningful on healpy projected axes (a
    projection really can map neighbouring points to opposite edges of the
    map) but destructive on plain lon/lat axes: the Natural Earth coastline's
    largest gap between consecutive vertices in a segment is 0.50 deg, while
    the default threshold is ~0.184 deg, so thousands of legitimate coastline
    links get deleted. Invisible on a whole-world plot; obvious when zoomed.
    """

    def setUp(self):
        self.fig, self.ax = plt.subplots()
        plt.sca(self.ax)

    def tearDown(self):
        plt.close(self.fig)

    @staticmethod
    def _nan_count(ax):
        x = ax.lines[0].get_xdata()
        return int(np.count_nonzero(np.isnan(x)))

    @staticmethod
    def _mixed_segments():
        """One sparse segment among mostly-dense ones, mirroring real data.

        Natural Earth is ~98% closely-spaced vertices (median gap 0.0184 deg)
        with a 2% tail out to 0.50 deg, so the median-relative threshold lands
        far below that tail. The dense segment here must dominate the median
        for the same reason -- an even sparse/dense split would put the median
        BETWEEN the two spacings and cut nothing, testing nothing.
        """
        sparse = (np.arange(0.0, 3.01, 0.30), np.full(11, 50.0))    # 10 gaps
        dense = (np.arange(0.0, 2.0, 0.01), np.full(200, 40.0))     # 199 gaps
        return [sparse, dense]

    def test_absolute_threshold_keeps_sparse_real_coastline_connected(self):
        # 0.30 deg is a perfectly ordinary Natural Earth gap, well under that
        # dataset's 0.50 deg maximum -- it must not be treated as an artifact.
        segments = self._mixed_segments()

        draw_coastline(segments, max_jump_deg=180.0, color="k")

        # Only the 2 inter-segment separators; no cuts inside either segment.
        self.assertEqual(self._nan_count(self.ax), len(segments))

    def test_absolute_threshold_still_cuts_a_true_antimeridian_wrap(self):
        # A segment that really does wrap +179 -> -179 must still be cut,
        # otherwise it draws a line straight across the whole map.
        wrapping = (np.array([178.0, 179.0, -179.0, -178.0]),
                     np.array([10.0, 10.0, 10.0, 10.0]))

        draw_coastline([wrapping], max_jump_deg=180.0, color="k")

        # 1 inter-segment separator + 1 cut at the wrap
        self.assertEqual(self._nan_count(self.ax), 2)

    def test_default_relative_heuristic_is_unchanged(self):
        # generate_mesh.py draws on healpy PROJECTED axes and relies on the
        # median-relative default; adding max_jump_deg must not alter it.
        segments = self._mixed_segments()

        draw_coastline(segments, color="k")

        # the sparse segment's 10 links all exceed 10 x the median -> cut,
        # on top of the 2 inter-segment separators
        self.assertEqual(self._nan_count(self.ax), 12)

    def test_real_coastline_has_no_spurious_cuts_on_plain_axes(self):
        segments = read_shp("coastline")

        draw_coastline(segments, max_jump_deg=180.0, color="k")

        # Natural Earth segments are pre-split and never wrap internally, so
        # the only NaNs should be the one separator per segment.
        self.assertEqual(self._nan_count(self.ax), len(segments))


if __name__ == "__main__":
    unittest.main()
