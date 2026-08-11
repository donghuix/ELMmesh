"""Regenerate tests/fixtures/land_mask_baseline.npz from the currently
checked-out land_mask() implementation.

This is a *characterization* fixture, not independently hand-verified: it
freezes today's output so future refactors can be checked for regressions
(see tests/test_land_mask.py). Only re-run this (and re-review the diff)
when land_mask()'s behavior is meant to change -- e.g. after fixing a real
correctness bug in it.

History: the pre-2026-08 implementation selected each ring's candidate cells
via a lon/lat bounding-box scan padded by a *flat degree* margin -- which
under-covers the needed longitude span near the poles (a fixed degree margin
covers cos(lat) less ground the closer to a pole you get). The 2026-08
refactor (see ring_candidates() in healpix_utils.py) replaced that with a
true spherical (great-circle) hp.query_disc radius, which fixed that bug as
a side effect: one previously-mismasked cell at (lon=87.5, lat=76.8), 38.3 km
from the nearest ring vertex and well inside a 50 km buffer, is now correctly
included. See tests/test_land_mask.py::test_polar_undercoverage_bug_is_fixed
for the standalone regression test pinning that specific case.

    PYTHONPATH=. python3 tests/fixtures/regenerate_baseline.py
"""
import os

import numpy as np
import healpy as hp

from healpix_utils import read_shp, land_mask

land_rings = read_shp("land")
ice_rings = read_shp("antarctic_ice_shelves_polys")

# Deterministic, diverse subset: a few big continents, a few mid-list rings,
# a few tail rings (small islands), and two Antarctic ice-shelf rings (the
# near-pole edge case the old lon/lat-degree bbox margin under-covers).
rings = (land_rings[:5] + land_rings[1000:1003] + land_rings[-3:]
         + ice_rings[:2])
print(f"fixture ring subset: {len(rings)} rings")

NSIDE = 64
BUFFER_KM = 50.0

mask = land_mask(NSIDE, rings=rings, buffer_km=BUFFER_KM)
print(f"nside={NSIDE} npix={hp.nside2npix(NSIDE)} mask.sum()={mask.sum()}")

# Ring geometry itself isn't persisted -- the test rebuilds the identical
# subset from the same (static, locally-cached) shapefiles via read_shp() +
# the same slice indices, so only nside/buffer_km/mask need to round-trip.
out_path = os.path.join(os.path.dirname(__file__), "land_mask_baseline.npz")
np.savez_compressed(out_path, mask=mask, nside=NSIDE, buffer_km=BUFFER_KM)
print(f"saved {out_path}")
