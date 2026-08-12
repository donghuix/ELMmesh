"""Shared test fixtures for SCRIP-file-based tests (tests/test_mesh_view.py,
tests/test_plot_mesh.py). Not itself a test module.
"""
import numpy as np
import healpy as hp

from healpix_utils import write_scrip


def write_tiny_scrip(path, nside=8, active_fraction=0.3, seed=0):
    """Write a small SCRIP file with a reproducible pseudo-random mask.

    Returns the boolean mask (length Npix) that was written, so callers can
    independently derive expected results (e.g. via mesh_view.coarse_tile_index)
    instead of hardcoding pixel ids.
    """
    npix = hp.nside2npix(nside)
    rng = np.random.default_rng(seed)
    mask = rng.random(npix) < active_fraction
    write_scrip(nside, mask, str(path), description="test fixture",
                compress=False)
    return mask
