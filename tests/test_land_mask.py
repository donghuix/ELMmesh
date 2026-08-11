"""Regression + scaling tests for healpix_utils.land_mask()'s coastal buffer.

No pytest dependency (none is installed in the `elmmesh` env) -- plain
unittest, runnable as:

    PYTHONPATH=. python3 tests/test_land_mask.py

Requires the Natural Earth shapefiles already cached under data/ (read_shp
reads local files and only hits the network if they're missing).
"""
import os
import time
import unittest

import numpy as np
import healpy as hp

from healpix_utils import read_shp, land_mask, ring_candidates, R_EARTH_KM

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "land_mask_baseline.npz")


class TestLandMaskBufferRegression(unittest.TestCase):
    """Output must not change across unrelated refactors of land_mask().

    NOTE: the fixture was regenerated once, alongside the hp.query_disc
    refactor, to fix a real bug in the pre-refactor candidate selection (a
    flat lon/lat degree-margin bbox that under-covers near the poles -- see
    test_polar_undercoverage_bug_is_fixed below for the specific case). This
    test only guards against *future* accidental changes; it is not itself
    proof the refactor was behavior-preserving.
    """

    @classmethod
    def setUpClass(cls):
        cls.land_rings = read_shp("land")
        cls.ice_rings = read_shp("antarctic_ice_shelves_polys")

    def test_matches_current_baseline(self):
        fixture = np.load(FIXTURE)
        rings = (self.land_rings[:5] + self.land_rings[1000:1003]
                 + self.land_rings[-3:] + self.ice_rings[:2])

        mask = land_mask(int(fixture["nside"]), rings=rings,
                          buffer_km=float(fixture["buffer_km"]))

        self.assertTrue(
            np.array_equal(mask, fixture["mask"]),
            f"land_mask() output changed: {mask.sum():,} active cells now "
            f"vs {fixture['mask'].sum():,} in the baseline fixture "
            f"({np.count_nonzero(mask != fixture['mask']):,} cells differ). "
            "If this is an intentional behavior change, re-run "
            "tests/fixtures/regenerate_baseline.py and explain why in its "
            "docstring.")

    def test_polar_undercoverage_bug_is_fixed(self):
        # Pixel (lon=87.5, lat=76.8) is 38.3 km from the nearest vertex of
        # ring #9 in this subset (Russian High Arctic) -- well inside a
        # 50 km buffer, verified independently via great-circle distance
        # (hp.ang2vec dot product), not by re-deriving land_mask()'s own
        # candidate-selection math. The pre-refactor bbox scan padded lon
        # and lat by the *same* flat degree margin (calibrated for 111 km/
        # degree), which at 77 deg N covers only ~11 km of actual longitude
        # ground distance (111 * cos(77 deg) ~= 25 km/degree) -- so it missed
        # this cell. hp.query_disc uses a true spherical radius and doesn't
        # have that flaw.
        nside = 64
        rings = (self.land_rings[:5] + self.land_rings[1000:1003]
                 + self.land_rings[-3:] + self.ice_rings[:2])

        target_vec = hp.ang2vec(87.5, 76.814, lonlat=True)
        dists_km = [
            (np.arccos(np.clip(hp.ang2vec(rlon, rlat, lonlat=True) @ target_vec,
                                -1.0, 1.0)) * R_EARTH_KM).min()
            for rlon, rlat in rings]
        self.assertLess(min(dists_km), 50.0,
                         "test setup broken: no ring within the 50km buffer "
                         "of the probe pixel any more")

        mask = land_mask(nside, rings=rings, buffer_km=50.0)
        pix = hp.ang2vec(87.5, 76.814, lonlat=True)
        ipix = hp.vec2pix(nside, *pix, nest=True)
        self.assertTrue(mask[ipix],
                         "cell within 50km of a ring boundary near the pole "
                         "was not flagged -- polar under-coverage regressed")


class TestRingCandidatesScaling(unittest.TestCase):
    """ring_candidates() must not scale with npix (the bug this fix targets).

    Calls the extracted candidate-selection helper directly -- it needs no
    lon/lat pixel arrays at all, only `nside` -- so this measures exactly the
    code path that used to scan the full npix-length arrays, without the
    unrelated (and unchanged) pix2ang/interior-inpoly2 cost that a full
    land_mask() timing would mix in.
    """

    @classmethod
    def setUpClass(cls):
        land_rings = read_shp("land")
        # A middling-sized real coastline ring (not a 4-vertex island, not a
        # multi-thousand-vertex continent) so per-call vertex-processing cost
        # is representative and doesn't drown out any npix-dependence.
        cls.rlon, cls.rlat = land_rings[1000]
        cls.lon_0, cls.lat_0 = float(np.mean(cls.rlon)), float(np.mean(cls.rlat))
        cls.buffer_rad = 50.0 / R_EARTH_KM

    def test_time_does_not_track_npix(self):
        SMALL_NSIDE, BIG_NSIDE = 1024, 65536   # 4096x npix ratio
        REPEATS = 200                          # smooth out per-call noise

        def timed(nside):
            t0 = time.perf_counter()
            for _ in range(REPEATS):
                ring_candidates(nside, self.rlon, self.rlat,
                                 self.lon_0, self.lat_0, self.buffer_rad)
            return (time.perf_counter() - t0) / REPEATS

        small_dt = timed(SMALL_NSIDE)
        big_dt = timed(BIG_NSIDE)
        npix_ratio = hp.nside2npix(BIG_NSIDE) / hp.nside2npix(SMALL_NSIDE)
        time_ratio = big_dt / small_dt

        # An O(npix) scan would track npix_ratio (~4096x) closely. A HEALPix
        # disc query's cost grows with nside only through the number of
        # candidate pixels actually returned (roughly npix**0.5 for a
        # fixed-size disc) and O(log nside) lookup overhead -- nowhere near
        # linear in npix.
        threshold = npix_ratio / 50
        self.assertLess(
            time_ratio, threshold,
            f"ring_candidates() time grew {time_ratio:.1f}x for a "
            f"{npix_ratio:.0f}x npix increase ({small_dt*1e6:.1f}us -> "
            f"{big_dt*1e6:.1f}us) -- still tracking npix")


if __name__ == "__main__":
    unittest.main()
