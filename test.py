"""
Generate and inspect a global HEALPix mesh at ~100 km base resolution.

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

import numpy as np
import healpy as hp
import matplotlib.pyplot as plt

R_EARTH_KM = 6371.0  # mean Earth radius


def nside_for_resolution(target_km, radius_km=R_EARTH_KM):
    """Return the power-of-two Nside whose pixel size is closest to target_km."""
    target_rad = target_km / radius_km
    # smallest valid nside is 1; grow by powers of two and pick the closest
    candidates = 2 ** np.arange(0, 20)
    resol_km = hp.nside2resol(candidates) * radius_km
    return int(candidates[np.argmin(np.abs(resol_km - target_km))])


def describe(nside, radius_km=R_EARTH_KM):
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
    """Overlay HEALPix cell edges on the currently active healpy projection.

    Call *after* hp.mollview / hp.gnomview etc. so the current axes' projector
    is used. `pixels` defaults to EVERY cell on the sphere. `step` sets the
    number of points sampled along each of the four cell edges.

    healpy's own projplot crashes on NaN, so we cannot NaN-separate polygons in
    lon/lat. Instead we project the corners to map x/y with the active axes'
    projector ourselves and put the NaN polygon breaks in *projected* space,
    where matplotlib's plot handles them fine -- so all ~50k cells draw in one
    call, in well under a second.

    Cells straddling the +/-180 meridian wrap to the opposite edge of the map in
    projected space; left alone they draw long lines straight across the figure.
    We detect those by their abnormal length and break them (segments longer
    than `jump_factor` x the median segment are cut with a NaN).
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


def cell_vertices(nside, pixels=None, nest=False, lonlat=True):
    """Return the 4 corner coordinates of HEALPix cells.

    Uses hp.boundaries with step=1, which gives the 4 corner unit vectors per
    cell (counterclockwise as seen from outside the sphere -- the order mesh
    formats like SCRIP/UGRID expect). `nest` must match how `pixels` are indexed.

    With lonlat=True (default) returns (lon, lat), each shaped (Ncell, 4), in
    degrees. With lonlat=False returns (theta, phi) in radians instead.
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

    Top panel: RING ordering "unrolled" to longitude x latitude, where each ring
    is a horizontal row -- numbering goes ring by ring N->S, and west->east
    within a ring (the gray line traces that sweep). This makes the RING scheme
    obvious, since on the sphere the rings are harder to read.

    Bottom panels: the same cells on the sphere, labeled in RING (left) and
    NESTED (right). Same cells in every panel; only the index differs. White
    cells, no fill -- just outlines and the numbers.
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
    target_km = 100.0
    nside = nside_for_resolution(target_km)
    print(f"Target base resolution: {target_km:.0f} km -> nearest Nside\n")
    npix = describe(nside)

    # Pixel centers as longitude/latitude (degrees). lonlat=True returns (lon, lat).
    ipix = np.arange(npix)
    lon, lat = hp.pix2ang(nside, ipix, lonlat=True)
    print(f"lon size is {lon.size}, lat size is {lat.size}")
    print(f"\nFirst 5 pixel centers (lon, lat):")
    for i in range(5):
        print(f"  pix {i:>6d}:  lon={lon[i]:8.3f}  lat={lat[i]:8.3f}")

    # Sanity check: every pixel has equal area (areas sum to full sphere).
    total_area = hp.nside2pixarea(nside) * npix
    print(f"\nSum of pixel areas = {total_area:.6f} sr (4*pi = {4*np.pi:.6f})")

    # Blank white map: only used to set up the projection so we can overlay the
    # cell outlines. No data is drawn in the cells (no color fill).
    blank = np.full(npix, np.nan)
    nside_coarse1 = nside // 2
    nside_coarse2 = nside // 4
    # --- Global view: mesh outlines only, no fill ---
    # Hair-thin line so the dense ~100 km mesh does not read as solid black.
    # (Cells crossing the +/-180 meridian draw thin streaks -- wrap artifact.)
    hp.mollview(blank, title=f"HEALPix mesh  Nside={nside}  (~100 km)  global",
                cbar=False, badcolor="white", bgcolor="white")
    draw_boundaries(nside, step=1, color="k", lw=0.1)      # all cells
    draw_boundaries(nside_coarse1, step=1, color="r", lw=0.2)  
    draw_boundaries(nside_coarse2, step=1, color="b", lw=0.3)  
    # --- Regional zoom: base mesh + a coarser mesh overlaid in a 2nd color ---
    # Coarsen by a factor of 4 in Nside, so each red cell covers 4x4 = 16 base
    # cells (see how the coarse grid nests exactly over the fine one).
    coarse_km = hp.nside2resol(nside_coarse1) * R_EARTH_KM
    center_lon, center_lat = 0.0, 30.0
    hp.gnomview(blank, rot=(center_lon, center_lat), reso=2.0, xsize=800,
                title=f"base Nside={nside} (~100 km, black)  vs  "
                      f"Nside={nside_coarse1} (~{coarse_km:.0f} km, red)",
                cbar=False, badcolor="white", bgcolor="white")
    draw_boundaries(nside, step=8, color="k", lw=0.4)            # base ~100 km
    draw_boundaries(nside_coarse1, step=8, color="red", lw=1.3)  # coarser overlay
    draw_boundaries(nside_coarse2, step=8, color="blue", lw=1.6)  # coarser overlay

    # --- RING vs NESTED numbering (small Nside so the indices are legible) ---
    show_ordering(nside=2)

    xv, yv = cell_vertices(nside, lonlat=True)
    print(f"xv shape: {xv.shape}, yv shape: {yv.shape}")
    print(f"\nFirst 10 pixel corners (lon, lat):")
    for i in range(10):
        print(f"  pix {i:>6d}:  lon={xv[i]}  lat={yv[i]}")

    plt.show()


if __name__ == "__main__":
    main()
