"""Pure logic behind plot_mesh.py's interactive viewer: reading SCRIP files
efficiently and building antimeridian-safe polygons for matplotlib. No
plotting or GUI code lives here (see plot_mesh.py) so all of it is directly
unit-testable without a display.

Key property this module leans on: write_scrip() (healpix_utils.py) writes
rows via np.flatnonzero() over a NESTED-ordered boolean mask, so a SCRIP
file's rows are always sorted by ascending healpix_id. Under NESTED
ordering, at a coarser nside_c, all fine cells descending from coarse tile
t occupy exactly the pixel-id range [t * 4**k, (t+1) * 4**k) where
k = log2(nside_fine / nside_c) -- a contiguous block. Combined, each coarse
tile's fine cells are a contiguous *slice of file rows*, found with a
handful of np.searchsorted calls instead of scanning the whole mesh.
"""
import numpy as np
import healpy as hp
import netCDF4 as nc


def load_mesh_index(nc_path, nside_override=None):
    """Open a SCRIP file and return (mesh_nside, healpix_id).

    healpix_id is read fully into memory as a single 1-D int array -- NOT
    the (n, 4) corner arrays, which stay on disk until a specific tile is
    requested (see read_cell_corners/read_cell_centers).

    Raises ValueError if the file predates write_scrip()'s `nside` global
    attribute and `nside_override` isn't given.
    """
    with nc.Dataset(nc_path) as ds:
        if nside_override is not None:
            mesh_nside = int(nside_override)
        elif hasattr(ds, "nside"):
            mesh_nside = int(ds.nside)
        else:
            raise ValueError(
                f"{nc_path} has no 'nside' global attribute (written "
                "before write_scrip() started recording it) -- "
                "regenerate the mesh, or pass --nside N")
        healpix_id = np.asarray(ds.variables["healpix_id"][:])
    return mesh_nside, healpix_id


def coarse_tile_index(healpix_id, mesh_nside, coarse_nside):
    """Bin ascending, NESTED `healpix_id` (at `mesh_nside`) into
    `coarse_nside` tiles.

    Returns (tile_ids, row_start, row_end): parallel arrays, one entry per
    coarse tile with >=1 active fine cell, `tile_ids` ascending.
    `healpix_id[row_start[i]:row_end[i]]` are exactly the fine cells (and
    file rows -- see module docstring) belonging to coarse tile
    `tile_ids[i]`.
    """
    k = 2 * (int(np.log2(mesh_nside)) - int(np.log2(coarse_nside)))
    coarse_npix = hp.nside2npix(coarse_nside)
    boundaries = np.arange(coarse_npix + 1, dtype=np.int64) << k
    idx = np.searchsorted(healpix_id, boundaries)
    counts = np.diff(idx)
    nonempty = np.flatnonzero(counts)
    return nonempty, idx[nonempty], idx[nonempty + 1]
