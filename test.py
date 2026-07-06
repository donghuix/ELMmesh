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

# Mirrors for a Natural Earth 10m physical layer ({name} = e.g. ne_10m_land).
# The naturalearthdata.com endpoint is frequently flaky (406/500); it redirects
# to the naciscdn.org CDN, which we try as a fallback mirror.
NE_PHYSICAL_MIRRORS = (
    "https://www.naturalearthdata.com/http//www.naturalearthdata.com/"
    "download/10m/physical/{name}.zip",
    "https://naciscdn.org/naturalearth/10m/physical/{name}.zip",
)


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
    last_err = None
    for tmpl in NE_PHYSICAL_MIRRORS:
        url = tmpl.format(name=name)
        try:
            print(f"Downloading {name} from {url} ...")
            # The server rejects the default urllib user-agent, so spoof a browser.
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as resp, open(zip_path, "wb") as f:
                f.write(resp.read())
            break
        except (urllib.error.URLError, urllib.error.HTTPError) as e:
            print(f"  failed ({e}); trying next mirror...")
            last_err = e
    else:
        raise RuntimeError(f"could not download {name}: {last_err}")

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    os.remove(zip_path)
    print(f"{name} extracted to {dest_dir}")
    return shp_path


def nside_for_resolution(target_km, radius_km=R_EARTH_KM):
    """Return the power-of-two Nside whose pixel size is closest to target_km."""
    candidates = 2 ** np.arange(0, 20)                 # Nside 1 .. ~500k
    resol_km = hp.nside2resol(candidates) * radius_km
    return int(candidates[np.argmin(np.abs(resol_km - target_km))])


def describe(nside, radius_km=R_EARTH_KM):
    """Print the mesh's Nside, cell count, pixel size and area; return Npix."""
    npix = hp.nside2npix(nside)
    resol_km = hp.nside2resol(nside) * radius_km
    pix_area_km2 = hp.nside2pixarea(nside) * radius_km**2
    print(f"Nside           : {nside}")
    print(f"Npix (cells)    : {npix:,}")
    print(f"Pixel size      : {resol_km:8.2f} km")
    print(f"Pixel area      : {pix_area_km2:12.2f} km^2")
    print(f"Ordering        : RING")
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


def land_mask(nside, rings=None, buffer_km=0.0, nest=False):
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

    With `buffer_km > 0`, a cell is land when its center lies within that
    distance of any ring. Each ring's boundary LINE is buffered in its own
    Azimuthal Equidistant CRS (centred on the ring, so distances are metric at
    every latitude, and a buffered ring never wraps or folds -- avoiding the
    antimeridian/pole artifacts of the flat lon/lat plane); cell centers are
    tested in that same CRS and the per-ring results OR-accumulated, which also
    sidesteps even-odd cancellation where buffers overlap. Buffering the LINE,
    not the filled ring, makes a hole contribute only a near-shore strip, not
    its whole basin. A lon/lat bbox prefilter keeps each inpoly2 call cheap.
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
    buffer_deg = buffer_km / (np.pi * R_EARTH_KM / 180.0)   # ~deg latitude margin
    wgs84 = CRS.from_epsg(4326)
    mask = np.zeros(npix, dtype=bool)
    for rlon, rlat in rings:
        ring = np.column_stack([rlon, rlat])
        if len(ring) < 4:                              # need >=3 distinct verts
            continue
        poly = Polygon(ring).buffer(0)                 # repair self-intersections
        if poly.is_empty:
            continue
        x0, y0, x1, y1 = poly.bounds                   # lon/lat bbox prefilter
        cand = np.flatnonzero((lat >= y0 - buffer_deg) & (lat <= y1 + buffer_deg) &
                              (lon >= x0 - buffer_deg) & (lon <= x1 + buffer_deg))
        if cand.size == 0:
            continue
        aeqd = CRS.from_proj4(
            f"+proj=aeqd +lat_0={float(np.mean(rlat))} "
            f"+lon_0={float(np.mean(rlon))} +datum=WGS84 +units=m +no_defs")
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
    print(f"land_mask: {int(mask.sum())} cells within {buffer_km:.0f} km "
          f"of {len(rings)} rings in {time.perf_counter() - t0:.2f}s")
    return mask


def draw_coastline(segments=None, jump_factor=10.0, **kwargs):
    """Overlay coastline polylines on the active healpy (or plain lon/lat) axes.

    Call *after* hp.mollview / hp.gnomview so the current axes' projector is
    used. `segments` is a list of (lon, lat) arrays, read via
    read_shp("coastline") if None. Same trick as draw_boundaries: NaN breaks
    go in *projected* space -- between segments and across antimeridian
    wrap-arounds (> `jump_factor` x the median segment) -- so everything draws
    in one plot call.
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
    with np.errstate(invalid="ignore"):
        big = np.flatnonzero(seg > np.nanmedian(seg) * jump_factor) + 1
    x = np.insert(x, big, np.nan)
    y = np.insert(y, big, np.nan)

    ax.plot(x, y, **kwargs)


def cell_vertices(nside, pixels=None, nest=False, lonlat=True):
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


def main():
    coastline = read_shp("coastline")
    print(f"Coastline: {len(coastline)} polyline segments\n")

    target_km = 50.0
    nside = nside_for_resolution(target_km)
    print(f"Target base resolution: {target_km:.0f} km -> nearest Nside\n")
    npix = describe(nside)

    # Pixel centers as longitude/latitude (degrees). lonlat=True returns (lon, lat).
    ipix = np.arange(npix)
    lon, lat = hp.pix2ang(nside, ipix, lonlat=True)
    # healpy returns lon in [0, 360); wrap to [-180, 180] to match the coastline.
    lon = (lon + 180.0) % 360.0 - 180.0

    # Sanity check: every pixel has equal area (areas sum to full sphere).
    total_area = hp.nside2pixarea(nside) * npix
    print(f"\nSum of pixel areas = {total_area:.6f} sr (4*pi = {4*np.pi:.6f})")

    # --- Land + ice-shelf mask: color each cell land / ice shelf / ocean ---
    mask = land_mask(nside)
    print(f"\nLand-ocean mask: {mask.sum()} / {mask.size} cells on land "
          f"({100 * mask.mean():.1f}%)")

    # Antarctic ice shelves are floating ice absent from the land layer; include
    # cells whose centre falls inside an ice-shelf polygon (same PIP test).
    ice_rings = read_shp("antarctic_ice_shelves_polys")
    ice_mask = land_mask(nside, rings=ice_rings)
    ice_only = ice_mask & ~mask                                 # ice beyond land
    domain = mask | ice_mask                                    # full model domain
    print(f"Antarctic ice shelves: {ice_only.sum()} extra cells "
          f"from {len(ice_rings)} rings")
    print(f"Domain (land + ice)  : {domain.sum()} / {domain.size} cells "
          f"({100 * domain.mean():.1f}%)")

    # Value 1.0 = land, 0.5 = ice shelf (lighter green in YlGn), 0.0 = ocean.
    field = np.where(mask, 1.0, 0.0)
    field[ice_only] = 0.5
    hp.mollview(field, title=f"HEALPix land + ice-shelf mask  Nside={nside}",
                cbar=False, cmap="YlGn", min=0, max=1, bgcolor="white")
    draw_boundaries(nside, step=1, color="k", lw=0.5)            # base mesh edges
    draw_coastline(coastline, color="b", lw=0.5)
    draw_coastline(ice_rings, color="c", lw=0.5)                 # ice-shelf edges
    print(f"\n mask shape: {mask.shape}, lon shape: {lon.shape}, lat shape: {lat.shape}")

    # --- Regional zoom: base mesh over the coastline ---
    center_lon, center_lat = 0.0, 30.0
    hp.gnomview(field, rot=(center_lon, center_lat), reso=2.0, xsize=800,
                title=f"base Nside={nside} (~{target_km:.0f} km)",
                cbar=False, badcolor="white", bgcolor="white")
    draw_boundaries(nside, step=8, color="k", lw=0.4)            # base mesh edges
    draw_coastline(coastline, color="g", lw=2.0)

    # --- RING vs NESTED numbering (small Nside so the indices are legible) ---
    # show_ordering(nside=2)

    xv, yv = cell_vertices(nside, lonlat=True)

    plt.figure(figsize=(12, 6))
    #plt.plot(lon, lat, "o", markersize=2, color="orange", label="pixel centers")
    #draw_coastline(coastline, color="green", lw=0.5)   # global coastline
    print(f"\n coastline: {len(coastline)} polyline segments")

    # --- All land polygon rings, each outlined in a different color ---
    land_rings = read_shp("land")
    print(f" land: {len(land_rings)} rings")

    # Cells within buf_km of any coast: buffer each ring in its own metric CRS
    # and test the cell centres there, OR-ing the per-ring results.
    buf_km = 50.0
    buf_mask = land_mask(nside, rings=land_rings, buffer_km=buf_km)
    print(f" cells within {buf_km:.0f} km of a coast: {buf_mask.sum()} "
          f"({100 * buf_mask.mean():.1f}%)")

    # Same buffered test for the ice-shelf rings: cells within buf_km of a shelf
    # edge. ice_buf_only is what the buffer newly adds beyond the land+ice domain.
    ice_buf_mask = land_mask(nside, rings=ice_rings, buffer_km=buf_km)
    ice_buf_only = ice_buf_mask & ~domain
    print(f" cells within {buf_km:.0f} km of an ice shelf: {ice_buf_mask.sum()} "
          f"({100 * ice_buf_mask.mean():.1f}%)")

    cmap = plt.get_cmap("hsv")
    for i, (rlon, rlat) in enumerate(land_rings):
        plt.plot(rlon, rlat, "-", lw=0.5, color=cmap(i / len(land_rings)))
    for rlon, rlat in ice_rings:                                # ice-shelf outlines
        plt.plot(rlon, rlat, "-", lw=0.5, color="c")
    plt.plot(lon[buf_mask & ~mask], lat[buf_mask & ~mask], "o", markersize=1,
             color="red", label=f"cells within {buf_km:.0f} km of coast")
    plt.plot(lon[mask], lat[mask], "o", markersize=1, color="black",
             label="pixel centers on land")
    plt.plot(lon[ice_only], lat[ice_only], "o", markersize=1, color="deepskyblue",
             label="ice-shelf cells")
    plt.plot(lon[ice_buf_only], lat[ice_buf_only], "o", markersize=1, color="orange",
             label=f"cells within {buf_km:.0f} km of ice shelf")
    plt.xlabel("longitude [deg]")
    plt.ylabel("latitude [deg]")
    plt.title(f"Natural Earth land rings ({len(land_rings)} rings)")
    plt.legend(markerscale=6, loc="lower left")
    plt.axis("equal")
    plt.show()


if __name__ == "__main__":
    main()
