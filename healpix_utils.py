"""
Generate and inspect a global HEALPix mesh with a land / ice-shelf / coast mask.

HEALPix (Hierarchical Equal Area isoLatitude Pixelization) tiles the sphere
into pixels that all have *exactly* the same area. The mesh is controlled by a
single parameter, Nside:

    Npix      = 12 * Nside^2          # total number of pixels
    pix_area  = 4*pi / Npix           # area of every pixel (steradians)
    resol     = sqrt(pix_area)        # characteristic linear pixel size (rad)

The sphere always starts as 12 base "diamonds"; raising Nside (a power of 2)
recursively splits each into 4, so the mesh is hierarchical. Pixels are ordered
either RING (north->south isolatitude rings, best for spherical harmonics) or
NESTED (quadtree order, best for neighbor lookups / coarsening). We use RING.

On Earth (R = 6371 km) the linear pixel size is roughly
    L ~ R * sqrt(pi/3) / Nside ~ 6519 / Nside  [km]
so Nside = 64 gives L ~ 102 km, the closest power-of-two to a 100 km target.
"""

import os
import time
import urllib.request
import zipfile

import numpy as np
import healpy as hp
import matplotlib.pyplot as plt
import shapefile  # pyshp, for reading the Natural Earth coastline shapefile
from inpoly import inpoly2  # fast point-in-polygon test for the land mask
from shapely.geometry import Polygon  # build the per-ring polygon to buffer
from shapely.ops import transform     # remap ring coords through a pyproj CRS
from pyproj import CRS, Transformer   # per-ring metric (AEQD) projection

R_EARTH_KM = 6371.0  # mean Earth radius

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def download_ne_physical(layer, data_dir=DATA_DIR):
    """Download and unzip a Natural Earth 10m physical layer if missing.

    Returns the path to the extracted `.shp`. Skips the download when the
    shapefile already exists; otherwise tries each mirror in order.
    """
    name = f"ne_10m_{layer}"
    dest_dir = os.path.join(data_dir, name)
    shp_path = os.path.join(dest_dir, name + ".shp")
    if os.path.exists(shp_path):
        return shp_path

    os.makedirs(dest_dir, exist_ok=True)
    zip_path = os.path.join(dest_dir, name + ".zip")
    mirrors = (
        "https://www.naturalearthdata.com/http//www.naturalearthdata.com/"
        "download/10m/physical/{name}.zip",
        "https://naciscdn.org/naturalearth/10m/physical/{name}.zip",
    )
    last_err = None
    for tmpl in mirrors:
        url = tmpl.format(name=name)
        try:
            print(f"  ↓  {name}")
            print(f"     {url}")
            # The server rejects the default urllib user-agent, so spoof a browser.
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as resp, open(zip_path, "wb") as f:
                f.write(resp.read())
            break
        except (urllib.error.URLError, urllib.error.HTTPError) as e:
            print(f"     failed ({e}); trying next mirror ...")
            last_err = e
    else:
        raise RuntimeError(f"could not download {name}: {last_err}")

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    os.remove(zip_path)
    print(f"  ✓  {name}  →  {dest_dir}")
    return shp_path


def nside_for_resolution(target_km, radius_km=R_EARTH_KM):
    """Return the power-of-two Nside whose pixel size is closest to target_km."""
    candidates = 2 ** np.arange(0, 20)                 # Nside 1 .. ~500k
    resol_km = hp.nside2resol(candidates) * radius_km
    return int(candidates[np.argmin(np.abs(resol_km - target_km))])


def describe(nside, nest=True, radius_km=R_EARTH_KM):
    """Print the mesh's Nside, cell count, pixel size and area; return Npix."""
    npix = hp.nside2npix(nside)
    resol_km = hp.nside2resol(nside) * radius_km
    pix_area_km2 = hp.nside2pixarea(nside) * radius_km**2
    ordering = "NESTED" if nest else "RING"
    W = 44
    print(f"── Mesh {'─' * (W - 7)}")
    print(f"  Nside      : {nside:>8}")
    print(f"  Cells      : {npix:>8,}")
    print(f"  Pixel size : {resol_km:>8.2f} km")
    print(f"  Pixel area : {pix_area_km2:>8.2f} km\u00b2")
    print(f"  Ordering   : {ordering}")
    return npix


def draw_boundaries(nside, pixels=None, step=4, jump_factor=10.0, **kwargs):
    """Overlay HEALPix cell edges on the active healpy projection.

    Call *after* hp.mollview / hp.gnomview so the current axes' projector is
    used. `pixels` defaults to every cell; `step` is points per cell edge.
    healpy's projplot crashes on NaN, so we project the corners to map x/y
    ourselves and put the NaN polygon breaks in *projected* space, drawing all
    cells in one plot call. Cells straddling the +/-180 meridian wrap to the
    opposite map edge; those segments are abnormally long (> `jump_factor` x
    the median) and are cut with a NaN.
    """
    if pixels is None:
        pixels = np.arange(hp.nside2npix(nside))
    pixels = np.atleast_1d(pixels)

    vecs = hp.boundaries(nside, pixels, step=step)         # (N, 3, 4*step)
    pts = np.transpose(vecs, (0, 2, 1)).reshape(-1, 3)     # (N*4*step, 3)
    ax = plt.gca()
    x, y = ax.proj.vec2xy(pts.T, direct=False)             # corners -> map x/y
    x = x.reshape(len(pixels), -1)
    y = y.reshape(len(pixels), -1)

    # close each polygon and NaN-separate them so cells don't connect
    nan = np.full((len(pixels), 1), np.nan)
    x = np.concatenate([x, x[:, :1], nan], axis=1).ravel()
    y = np.concatenate([y, y[:, :1], nan], axis=1).ravel()

    # cut wrap-around segments (and any other huge jumps) by inserting a NaN
    seg = np.hypot(np.diff(x), np.diff(y))
    with np.errstate(invalid="ignore"):
        big = np.flatnonzero(seg > np.nanmedian(seg) * jump_factor) + 1
    x = np.insert(x, big, np.nan)
    y = np.insert(y, big, np.nan)

    ax.plot(x, y, **kwargs)


def read_polygon_rings(shp_path):
    """Parse a shapefile into a list of (lon, lat) ring arrays (degrees).

    One array per polygon ring or polyline part, lon in [-180, 180]; multi-part
    shapes (e.g. a polygon plus its holes) are split into separate rings.
    """
    sf = shapefile.Reader(shp_path)
    rings = []
    for shape in sf.shapes():
        pts = np.asarray(shape.points, dtype=float)
        if len(pts) == 0:
            continue
        starts = list(shape.parts) + [len(pts)]        # ring boundaries
        for a, b in zip(starts[:-1], starts[1:]):
            rings.append((pts[a:b, 0], pts[a:b, 1]))
    return rings


def read_shp(layer):
    """Download (if needed) and read a Natural Earth 10m physical layer.

    `layer` is e.g. "coastline" (polylines), "land" (polygon rings), or
    "antarctic_ice_shelves_polys" (the floating ice shelves absent from the
    'land' layer). Returns a list of (lon, lat) arrays in degrees, one per
    polyline part or polygon ring, ready to draw or to feed to land_mask.
    """
    return read_polygon_rings(download_ne_physical(layer))


def rings_to_node_edge(rings):
    """Build inpoly2's (node, edge) graph from an iterable of (N, 2) ring vertices.

    Stacks all vertices into one (M, 2) `node` array plus (P, 2) i->i+1 `edge`
    pairs wrapping each ring closed. A repeated closing vertex (shapefile and
    shapely rings carry one) is dropped, and rings with < 3 distinct vertices
    are skipped. Merging every ring into one graph lets inpoly2's even-odd
    rule subtract nested holes in a single call.
    """
    nodes, edges, offset = [], [], 0
    for ring in rings:
        ring = np.asarray(ring, dtype=float)
        if len(ring) >= 2 and np.array_equal(ring[0], ring[-1]):
            ring = ring[:-1]                           # drop repeated closing vertex
        n = len(ring)
        if n < 3:
            continue
        idx = np.arange(n)
        edges.append(np.column_stack([idx, np.roll(idx, -1)]) + offset)  # i->i+1
        nodes.append(ring)
        offset += n
    return np.concatenate(nodes), np.concatenate(edges)


def ring_candidates(nside, rlon, rlat, lon_0, lat_0, buffer_rad, nest=True):
    """Pixel indices within `buffer_rad` (great-circle, radians) of a ring.

    `(lon_0, lat_0)` is the ring's reference center (degrees); `(rlon, rlat)`
    its vertices (degrees). Finds candidates with `hp.query_disc` -- a
    HEALPix hierarchical lookup -- around a disc large enough to cover every
    ring vertex plus the buffer, so cost depends on the ring's own extent and
    local pixel density, not on `npix`. This replaces scanning a lon/lat
    bounding box against the full pixel array, which was O(rings x npix) and
    dominated land_mask()'s runtime at high resolution.

    `inclusive=True` makes the disc a safe superset (may include a few extra
    pixels near its edge); callers still test each candidate exactly (e.g.
    via inpoly2), so a superset never changes the result. Being a true
    spherical radius, it also doesn't share the flat lon/lat degree-margin
    bbox's flaw of under-covering the needed longitude span near the poles.
    """
    center_vec = hp.ang2vec(lon_0, lat_0, lonlat=True)
    vert_vec = hp.ang2vec(rlon, rlat, lonlat=True)
    max_vert_angle = np.arccos(np.clip(vert_vec @ center_vec, -1.0, 1.0)).max()
    radius = min(max_vert_angle + buffer_rad + 1e-6, np.pi)  # tiny safety margin
    return hp.query_disc(nside, center_vec, radius, nest=nest, inclusive=True)


def land_mask(nside, rings=None, buffer_km=0.0, nest=True):
    """Binary land/ocean mask for every HEALPix cell at `nside`.

    Returns a boolean array of length Npix: True where the cell counts as land.
    `rings` defaults to read_shp("land"); healpy's [0, 360) center longitudes
    are wrapped to [-180, 180] to match the polygons first.

    With `buffer_km` falsy (default), a cell is land when its *center* falls
    inside the rings, tested with inpoly2 (a sorted-sweep even-odd algorithm,
    ~100x faster than matplotlib's contains_points) against one merged
    (node, edge) graph -- so nested holes like the Caspian Sea read as ocean.
    The rings are pre-clipped to lon [-180, 180], so no antimeridian or pole
    special-casing is needed in this planar test.

    With `buffer_km > 0`, a cell is land when its center falls *inside* the
    rings (point-in-polygon, same as the buffer_km=0 case) **or** lies within
    that distance of any ring boundary. The interior test uses one merged
    inpoly2 graph; the coastal-strip test buffers each ring boundary LINE in
    its own Azimuthal Equidistant CRS and OR-accumulates the per-ring results.
    Candidate cells for each ring are found with `hp.query_disc` (a HEALPix
    hierarchical query) rather than scanning the full pixel array, so the
    coastal-strip test's cost no longer scales with `npix` per ring -- see
    the loop below.
    """
    npix = hp.nside2npix(nside)
    lon, lat = hp.pix2ang(nside, np.arange(npix), nest=nest, lonlat=True)
    lon = (lon + 180.0) % 360.0 - 180.0

    if rings is None:
        rings = read_shp("land")

    if not buffer_km:                                  # plain point-in-polygon
        node, edge = rings_to_node_edge(
            np.column_stack([rlon, rlat]) for rlon, rlat in rings)
        inside, _on = inpoly2(np.column_stack([lon, lat]), node, edge)
        return inside

    t0 = time.perf_counter()

    # Interior cells: plain point-in-polygon on the merged graph.
    node, edge = rings_to_node_edge(
        np.column_stack([rlon, rlat]) for rlon, rlat in rings)
    interior, _on = inpoly2(np.column_stack([lon, lat]), node, edge)
    mask = interior.copy()

    # Coastal-strip cells: buffer each ring boundary and OR the results.
    buffer_rad = buffer_km / R_EARTH_KM                      # buffer angle, radians
    wgs84 = CRS.from_epsg(4326)
    for rlon, rlat in rings:
        ring = np.column_stack([rlon, rlat])
        if len(ring) < 4:                              # need >=3 distinct verts
            continue
        poly = Polygon(ring).buffer(0)                 # repair self-intersections
        if poly.is_empty:
            continue
        lon_0, lat_0 = float(np.mean(rlon)), float(np.mean(rlat))
        cand = ring_candidates(nside, rlon, rlat, lon_0, lat_0, buffer_rad, nest=nest)
        if cand.size == 0:
            continue
        aeqd = CRS.from_proj4(
            f"+proj=aeqd +lat_0={lat_0} +lon_0={lon_0} +datum=WGS84 +units=m +no_defs")
        fwd = Transformer.from_crs(wgs84, aeqd, always_xy=True).transform
        buf_m = transform(fwd, poly).boundary.buffer(buffer_km * 1000.0)  # coast strip
        node, edge = rings_to_node_edge(                # exterior + holes of each part
            r.coords
            for part in getattr(buf_m, "geoms", [buf_m])   # Polygon / Multi / Collection
            if part.geom_type == "Polygon"
            for r in [part.exterior, *part.interiors])
        cx, cy = fwd(lon[cand], lat[cand])             # candidate cells -> same CRS
        good = np.isfinite(cx) & np.isfinite(cy)       # drop antipodal projections
        inside, _on = inpoly2(np.column_stack([cx[good], cy[good]]), node, edge)
        mask[cand[good][inside]] = True
    print(f"  land_mask  : {int(mask.sum()):,} cells within {buffer_km:.0f} km "
          f"of {len(rings):,} rings  [{time.perf_counter() - t0:.2f}s]")
    return mask


def draw_coastline(segments=None, jump_factor=10.0, max_jump_deg=None, **kwargs):
    """Overlay coastline polylines on the active healpy (or plain lon/lat) axes.

    Call *after* hp.mollview / hp.gnomview so the current axes' projector is
    used. `segments` is a list of (lon, lat) arrays, read via
    read_shp("coastline") if None. Same trick as draw_boundaries: NaN breaks
    go in *projected* space -- between segments and across antimeridian
    wrap-arounds -- so everything draws in one plot call.

    How a "wrap-around" is recognised depends on the axes:

    `jump_factor` (default) cuts anything longer than that multiple of the
    MEDIAN link. That is right for a projection, where the map coordinates of
    two neighbouring points can legitimately land on opposite edges, and the
    scale of a "huge" jump is only knowable relative to the rest.

    `max_jump_deg`, when given, cuts on an ABSOLUTE lon/lat distance instead
    and ignores `jump_factor`. Use it on plain unprojected axes, where the
    relative rule misfires badly: Natural Earth's coastline has a median link
    of 0.018 deg and a maximum of 0.50 deg, so `10 x median` (~0.18 deg) sits
    inside the normal spread and deletes ~8,000 real links. That damage is
    sub-pixel on a whole-world plot but obvious once zoomed in. Pass 180.0 to
    cut only a genuine antimeridian wrap.
    """
    if segments is None:
        segments = read_shp("coastline")
    lons, lats, breaks = [], [], []
    n = 0
    for lon_seg, lat_seg in segments:
        lons.append(lon_seg)
        lats.append(lat_seg)
        n += len(lon_seg)
        breaks.append(n)                               # NaN-separate each part
    lon = np.concatenate(lons)
    lat = np.concatenate(lats)

    ax = plt.gca()
    if hasattr(ax, "proj"):                            # healpy projection axes
        vec = hp.ang2vec(lon, lat, lonlat=True)        # (N, 3) unit vectors
        x, y = ax.proj.vec2xy(vec.T, direct=False)     # lon/lat -> map x/y
    else:                                              # plain lon/lat axes
        x, y = lon, lat
    x = np.insert(x, breaks, np.nan)
    y = np.insert(y, breaks, np.nan)

    # cut wrap-around segments (and any other huge jumps) by inserting a NaN
    seg = np.hypot(np.diff(x), np.diff(y))
    threshold = (max_jump_deg if max_jump_deg is not None
                 else np.nanmedian(seg) * jump_factor)
    with np.errstate(invalid="ignore"):
        big = np.flatnonzero(seg > threshold) + 1
    x = np.insert(x, big, np.nan)
    y = np.insert(y, big, np.nan)

    ax.plot(x, y, **kwargs)


def cell_vertices(nside, pixels=None, nest=True, lonlat=True):
    """Return the 4 corner coordinates of HEALPix cells, each shaped (Ncell, 4).

    Corners come from hp.boundaries(step=1), counterclockwise as seen from
    outside the sphere -- the order mesh formats like SCRIP/UGRID expect.
    `nest` must match how `pixels` are indexed. Returns (lon, lat) in degrees,
    or (theta, phi) in radians with lonlat=False.
    """
    if pixels is None:
        pixels = np.arange(hp.nside2npix(nside))
    pixels = np.atleast_1d(pixels)

    vecs = hp.boundaries(nside, pixels, step=1, nest=nest)   # (N, 3, 4) unit vecs
    corners = np.transpose(vecs, (0, 2, 1)).reshape(-1, 3)   # (N*4, 3)
    a, b = hp.vec2ang(corners, lonlat=lonlat)
    return a.reshape(-1, 4), b.reshape(-1, 4)


def write_scrip(nside, mask, filename, nest=True, description="", author="",
                chunk=2_000_000, compress=True):
    """Write a SCRIP-format NetCDF grid file for the active HEALPix cells.

    Parameters
    ----------
    nside       : int
                  HEALPix Nside parameter (power of 2); controls resolution.
    mask        : bool array, shape (Npix,)
                  Boolean mask of active cells (True = include). Only these
                  cells are written; grid_size = mask.sum().
    filename    : str
                  Output NetCDF file path.
    nest        : bool, optional (default True)
                  Pixel ordering of `mask`. Must match the ordering used when
                  the mask was built. True = NESTED, False = RING.
    description : str, optional
                  Human-readable description of the mesh written as the
                  global attribute ``description``.
    author      : str, optional
                  Developer / creator name written as the global attribute
                  ``author``.
    chunk       : int, optional (default 2,000,000)
                  Number of cells whose centers/corners are computed and
                  written per pass. Centers and corners are streamed to disk in
                  slices so the full-resolution corner arrays never all live in
                  memory at once. ``hp.boundaries`` allocates an (n, 3, 4)
                  float64 array (~96 bytes/cell), several times over; at
                  Nside 4096 (~69M active cells) doing it in one shot needs tens
                  of GB and gets OOM-killed. This bounds peak RAM to ~O(chunk);
                  it does NOT change the on-disk layout (the file is identical
                  to a single-shot write) and works for any NetCDF format.
    compress    : bool, optional (default True)
                  If True, store the per-cell variables with NetCDF4 chunked
                  storage + zlib compression (much smaller file for large
                  meshes; the constant grid_imask/grid_area shrink to almost
                  nothing). NetCDF4-only feature -- requires a NetCDF4 reader
                  (ESMF, ncremap, xarray all handle it) and is unavailable for
                  classic NetCDF-3. Set False for an uncompressed file when a
                  downstream tool needs classic NetCDF-3.
    """
    import netCDF4 as nc

    healpix_id = np.flatnonzero(mask)            # NESTED pixel indices of active cells
    n = len(healpix_id)
    area = hp.nside2pixarea(nside)               # steradians; same for every cell

    # zlib compression needs chunked storage; align the disk chunk to the write
    # loop so each pass fills whole chunks. 1-D vars use (chunk,), corner vars
    # (chunk, 4). Empty grids get no chunksizes (0-length chunks are illegal).
    kw1 = dict(zlib=True, complevel=4, chunksizes=(min(chunk, n),)) \
        if compress and n else {}
    kw2 = dict(zlib=True, complevel=4, chunksizes=(min(chunk, n), 4)) \
        if compress and n else {}

    with nc.Dataset(filename, "w") as ds:
        if description:
            ds.description = description
        if author:
            ds.author = author
        ds.nside = nside          # lets readers (e.g. plot_mesh.py) turn
                                   # healpix_id back into a quadtree without
                                   # already knowing the mesh resolution

        ds.createDimension("grid_size",    n)
        ds.createDimension("grid_corners", 4)
        ds.createDimension("grid_rank",    1)

        ds.createVariable("grid_dims", "i4", ("grid_rank",))[:] = n

        center_lat = ds.createVariable("grid_center_lat", "f8", ("grid_size",), **kw1)
        center_lat.units = "degrees"
        center_lon = ds.createVariable("grid_center_lon", "f8", ("grid_size",), **kw1)
        center_lon.units = "degrees"
        corner_lat = ds.createVariable("grid_corner_lat", "f8",
                                       ("grid_size", "grid_corners"), **kw2)
        corner_lat.units = "degrees"
        corner_lon = ds.createVariable("grid_corner_lon", "f8",
                                       ("grid_size", "grid_corners"), **kw2)
        corner_lon.units = "degrees"
        imask     = ds.createVariable("grid_imask", "i4", ("grid_size",), **kw1)
        grid_area = ds.createVariable("grid_area",  "f8", ("grid_size",), **kw1)
        hp_id     = ds.createVariable("healpix_id", "i4", ("grid_size",), **kw1)

        # Stream centers/corners to disk chunk-by-chunk so the (n, 3, 4) corner
        # arrays are never fully materialized -- keeps peak RAM ~O(chunk).
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            pix = healpix_id[i:j]
            lon_c, lat_c = hp.pix2ang(nside, pix, nest=nest, lonlat=True)
            lon_v, lat_v = cell_vertices(nside, pixels=pix, nest=nest, lonlat=True)
            center_lat[i:j] = lat_c
            center_lon[i:j] = lon_c
            corner_lat[i:j, :] = lat_v
            corner_lon[i:j, :] = lon_v
            imask[i:j] = 1
            grid_area[i:j] = area
            hp_id[i:j] = pix

    print(f"  wrote {filename}  ({n:,} cells, Nside={nside})")


def show_ordering(nside=2):
    """Figure explaining HEALPix pixel numbering.

    Top: RING ordering "unrolled" to lon x lat, one horizontal row per ring
    (numbering runs N->S, W->E within a ring; the gray line traces the sweep).
    Bottom: the same cells on the sphere, labeled in RING (left) and NESTED
    (right) -- identical cells, only the index differs.
    """
    npix = hp.nside2npix(nside)
    ring_idx = np.arange(npix)
    nest_idx = hp.ring2nest(nside, ring_idx)          # nested label per cell
    print(f"ring indices: {ring_idx[:5]}")
    print(f"nest indices: {nest_idx[:5]}")
    lon, lat = hp.pix2ang(nside, ring_idx, lonlat=True)
    theta = hp.pix2ang(nside, ring_idx)[0]            # colatitude -> ring id
    _, ring0 = np.unique(np.round(theta, 6), return_inverse=True)
    ring = ring0 + 1                                  # ring number, 1 = north
    blank = np.full(npix, np.nan)

    plt.figure(figsize=(12, 8))

    # --- top: RING unrolled (lon x lat), each ring a horizontal row ---
    ax = plt.subplot(2, 1, 1)
    for r in np.unique(ring):
        ax.axhline(lat[ring == r][0], color="0.9", lw=8, zorder=0)
    ax.plot(lon, lat, "-", color="0.6", lw=0.8, zorder=1)        # sweep path
    ax.scatter(lon, lat, s=340, facecolor="white", edgecolor="k", zorder=2)
    for i in ring_idx:
        ax.text(lon[i], lat[i], str(i), ha="center", va="center",
                fontsize=8, zorder=3)
    for r in np.unique(ring):
        m = ring == r
        ax.text(366, lat[m][0], f"ring {r}: {m.sum()} cells", va="center",
                fontsize=8, color="navy")
    ax.set_xlim(-12, 415)
    ax.set_ylim(-95, 95)
    ax.set_xlabel("longitude [deg]  (each ring swept W->E)")
    ax.set_ylabel("latitude [deg]")
    ax.set_title(f"RING ordering 'unrolled' (Nside={nside}): "
                 "rings N->S, W->E within a ring")

    # --- bottom: same cells on the sphere, RING vs NESTED labels ---
    for sub, labels, name in [(223, ring_idx, "RING"), (224, nest_idx, "NESTED")]:
        hp.mollview(blank, sub=sub, cbar=False, badcolor="white", bgcolor="white",
                    title=f"{name} ordering (Nside={nside})")
        draw_boundaries(nside, color="k", lw=0.6)
        for i in range(npix):
            hp.projtext(lon[i], lat[i], str(labels[i]), lonlat=True,
                        ha="center", va="center", fontsize=8)
