"""
Demo: build a global HEALPix mesh, compute land / ice-shelf / coast masks,
and visualize the result.  All mesh logic lives in healpix_utils.py.

Usage:
    python generate_mesh.py [--target-km 10] [--buf-km 50]
"""

import argparse

import numpy as np
import healpy as hp
import matplotlib.pyplot as plt

from healpix_utils import (
    read_shp,
    nside_for_resolution,
    describe,
    land_mask,
    draw_boundaries,
    draw_coastline,
    cell_vertices,
    write_scrip,
)


def main(target_km=100.0, buf_km=50.0, plot=False, compress=True):
    W = 44

    coastline = read_shp("coastline")
    land_rings = read_shp("land")
    ice_rings  = read_shp("antarctic_ice_shelves_polys")

    print(f"── Input {'─' * (W - 8)}")
    print(f"  Coastline  : {len(coastline):>6,} segments")
    print(f"  Land rings : {len(land_rings):>6,} rings")
    print(f"  Ice rings  : {len(ice_rings):>6,} rings")

    nside = nside_for_resolution(target_km)
    print()
    npix = describe(nside)
    total_area = hp.nside2pixarea(nside) * npix
    print(f"  Target res : {target_km:.0f} km  →  Nside = {nside}")
    print(f"  Sphere     : {total_area:.6f} sr  (4\u03c0 = {4*np.pi:.6f})")
    print("─" * W)

    print(f"\n── Masks {'─' * (W - 8)}")
    land = land_mask(nside, rings=land_rings, buffer_km=buf_km)
    ice  = land_mask(nside, rings=ice_rings,  buffer_km=buf_km)
    ice_only  = ice & ~land
    mask       = land | ice
    print(f"  Land       : {land.sum():>6,} / {npix:,}  ({100*land.mean():.1f}%)")
    print(f"  Ice shelf  : {ice_only.sum():>6,} extra  ({len(ice_rings)} rings)")
    print(f"  Domain     : {mask.sum():>6,} / {npix:,}  ({100*mask.mean():.1f}%)")
    print("─" * W)

    scrip_path = f"SCRIPgrid_land_domain_{target_km:.0f}km_{buf_km:.0f}km.nc"
    write_scrip(nside, mask, scrip_path,
                description=f"Global HEALPix land+ice mesh, Nside={nside}, "
                            f"target resolution {target_km:.0f} km, NESTED ordering",
                author="Donghui Xu", compress=compress)

    # Visualization builds full-Npix arrays (lon/lat/field) and draws every
    # cell -- fine at coarse resolution, but infeasible for fine meshes (a
    # 201M-cell mollview + millions of scatter markers exhausts memory). Off by
    # default; only render when asked and the mesh is small enough.
    if not plot:
        return
    PLOT_MAX_NPIX = 5_000_000
    if npix > PLOT_MAX_NPIX:
        print(f"  skipping plots: {npix:,} cells > {PLOT_MAX_NPIX:,} "
              f"(too large to visualize; use a coarser --target-km)")
        return

    ipix = np.arange(npix)
    lon, lat = hp.pix2ang(nside, ipix, nest=True, lonlat=True)
    lon = (lon + 180.0) % 360.0 - 180.0

    field = np.where(land, 1.0, 0.0)
    field[ice_only] = 0.5
    hp.mollview(field, title=f"HEALPix land + ice-shelf mask  Nside={nside}",
                cbar=False, cmap="YlGn", min=0, max=1, bgcolor="white", nest=True)
    draw_boundaries(nside, step=1, color="k", lw=0.5)
    draw_coastline(coastline, color="b", lw=0.5)
    draw_coastline(ice_rings, color="c", lw=0.5)

    center_lon, center_lat = 0.0, 30.0
    hp.gnomview(field, rot=(center_lon, center_lat), reso=2.0, xsize=800,
                title=f"base Nside={nside} (~{target_km:.0f} km)",
                cbar=False, badcolor="white", bgcolor="white", nest=True)
    draw_boundaries(nside, step=8, color="k", lw=0.4)
    draw_coastline(coastline, color="g", lw=2.0)

    xv, yv = cell_vertices(nside, lonlat=True)

    plt.figure(figsize=(12, 6))

    cmap = plt.get_cmap("hsv")
    for i, (rlon, rlat) in enumerate(land_rings):
        plt.plot(rlon, rlat, "-", lw=0.5, color=cmap(i / len(land_rings)))
    for i, (rlon, rlat) in enumerate(ice_rings):
        plt.plot(rlon, rlat, "-", lw=0.5, color=cmap(i / len(ice_rings)))
    plt.plot(lon[land], lat[land], "o", markersize=1, color="black",
             label="land cells")
    plt.plot(lon[ice_only], lat[ice_only], "o", markersize=1, color="deepskyblue",
             label="ice-shelf cells")
    plt.xlabel("longitude [deg]")
    plt.ylabel("latitude [deg]")
    plt.title(f"Natural Earth land rings ({len(land_rings)} rings)")
    plt.legend(markerscale=6, loc="lower left")
    plt.axis("equal")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a global HEALPix land mesh.")
    parser.add_argument("--target-km", type=float, default=100.0,
                        help="Target mesh resolution in km (default: 100)")
    parser.add_argument("--buf-km", type=float, default=50.0,
                        help="Coast/ice-shelf buffer distance in km (default: 50)")
    parser.add_argument("--plot", action="store_true",
                        help="Render diagnostic figures after writing the mesh "
                             "(off by default; only for small/coarse meshes)")
    parser.add_argument("--compress", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="zlib-compress the NetCDF output (default: on; "
                             "use --no-compress for uncompressed / NetCDF-3 use)")
    args = parser.parse_args()
    main(target_km=args.target_km, buf_km=args.buf_km, plot=args.plot,
         compress=args.compress)
