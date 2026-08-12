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
from healpix_utils import cell_vertices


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


def unwrap_cell_lon(corner_lon, corner_lat):
    """Shift each cell's own corner longitudes to be contiguous, per cell.

    `corner_lon`, `corner_lat`: (N, 4) degrees. A cell that doesn't straddle
    the antimeridian is unaffected; one that does (e.g. corners at 179 deg
    and -179 deg -- 2 deg apart on the sphere but ~358 deg apart as raw
    numbers) gets one side shifted by +/-360 so it plots as a small local
    polygon instead of one spanning the whole map. Output values may fall
    outside [-180, 180], which is fine for local plotting.

    Two subtleties drive the implementation:

    * The reference longitude must be a point actually ON the cell. The
      cell's raw mean is not: for an antimeridian-straddling cell the mean
      of 179 and -179 is 0 -- the opposite side of the globe -- leaving
      every corner less than 180 deg away, so nothing shifts and the bug is
      silent. We use the corner furthest from a pole instead.
    * At a pole, longitude is undefined, and healpy hands back an arbitrary
      value (0/90/180/270) for a cell's polar corner that can sit far from
      the rest of the cell. Each of the 8 pole-touching cells in any mesh
      would otherwise draw a spurious spike across the map. We place such a
      corner midway between its two neighbours, closing the wedge cleanly.
    """
    ref_idx = np.argmin(np.abs(corner_lat), axis=1)          # furthest from a pole
    ref = np.take_along_axis(corner_lon, ref_idx[:, None], axis=1)
    out = corner_lon + 360.0 * np.round((ref - corner_lon) / 360.0)

    polar = np.abs(np.abs(corner_lat) - 90.0) < 1e-9         # longitude undefined here
    if polar.any():
        prev_lon = np.roll(out, 1, axis=1)
        next_lon = np.roll(out, -1, axis=1)
        out = np.where(polar, 0.5 * (prev_lon + next_lon), out)
    return out


def wrap_lon(lon):
    """Convert healpy's [0, 360) longitudes to the [-180, 180) the viewer plots.

    healpy -- and so cell_vertices(), and so the grid_corner_lon values
    write_scrip() puts in the file -- reports longitude in [0, 360). The
    viewer's overview axes run -180 to 180, where raw [0, 360) values would
    put every tile east of the prime meridian off-screen. Matches the same
    wrap healpix_utils.land_mask() applies to cell centers.
    """
    return (lon + 180.0) % 360.0 - 180.0


def cell_polygons(corner_lon, corner_lat):
    """(N, 4) lon/lat corner arrays -> list of (4, 2) vertex arrays, one per
    cell, ready for matplotlib.collections.PolyCollection. Longitudes are
    wrapped to [-180, 180) and unwrapped per-cell first (see wrap_lon /
    unwrap_cell_lon) so antimeridian-straddling cells don't draw as a polygon
    spanning the whole map.
    """
    lon = unwrap_cell_lon(wrap_lon(corner_lon), corner_lat)
    return list(np.stack([lon, corner_lat], axis=-1))


def coarse_tile_outline_lines(coarse_nside, tile_ids):
    """Boundary polylines for the given coarse HEALPix tile ids, ready for
    one ax.plot() call on plain (unprojected) lon/lat axes.

    Analogous to healpix_utils.draw_boundaries(), but for plain axes instead
    of an active healpy projection: corners come straight from
    cell_vertices() in lon/lat degrees, no map-projection step needed.
    Longitudes are wrapped to [-180, 180) and then unwrapped per-cell (see
    wrap_lon / unwrap_cell_lon, in that order -- the unwrap has to run last
    so it can pull a tile straddling the new +/-180 seam back together), so
    a tile at the seam draws as a small local polygon instead of a line
    straight across the map. Because each tile's points are already
    NaN-separated from the next by construction, no additional "big jump"
    detection (unlike draw_boundaries, which works in projected map
    coordinates) is needed.
    """
    lon, lat = cell_vertices(coarse_nside, pixels=tile_ids, nest=True, lonlat=True)
    lon = unwrap_cell_lon(wrap_lon(lon), lat)
    nan = np.full((len(tile_ids), 1), np.nan)
    x = np.concatenate([lon, lon[:, :1], nan], axis=1).ravel()
    y = np.concatenate([lat, lat[:, :1], nan], axis=1).ravel()
    return x, y


def read_cell_corners(nc_path, row_start, row_end):
    """Read grid_corner_lon/grid_corner_lat for file rows [row_start,
    row_end) -- a single contiguous NetCDF slice, never the whole mesh.
    """
    with nc.Dataset(nc_path) as ds:
        lon = np.asarray(ds.variables["grid_corner_lon"][row_start:row_end, :])
        lat = np.asarray(ds.variables["grid_corner_lat"][row_start:row_end, :])
    return lon, lat


def read_cell_centers(nc_path, row_start, row_end):
    """Read grid_center_lon/grid_center_lat for file rows [row_start,
    row_end) -- lighter than read_cell_corners, used for the huge-tile
    scatter fallback (see plot_mesh.py).
    """
    with nc.Dataset(nc_path) as ds:
        lon = np.asarray(ds.variables["grid_center_lon"][row_start:row_end])
        lat = np.asarray(ds.variables["grid_center_lat"][row_start:row_end])
    return lon, lat
