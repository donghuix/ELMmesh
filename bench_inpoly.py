"""
Benchmark: inpoly.inpoly2 vs matplotlib.path.Path.contains_points.

Both answer the same question used to build the land mask in test.py: for a set
of query points (HEALPix cell centers), which fall inside the Natural Earth land
polygons? We build each method's geometry once, then time *only* the query call
across several mesh resolutions (i.e. increasing numbers of query points).

  - matplotlib: one compound Path of every land ring; Path.contains_points(pts).
  - inpoly:     a (node, edge) piecewise-linear graph of every ring; inpoly2.

Semantic note: inpoly2 uses a crossing-number (even-odd) rule, so nested rings
are treated as holes (e.g. the Caspian Sea reads as ocean). The compound Path
does NOT subtract holes. We therefore also report how many points the two
methods disagree on, so the speed numbers are not mistaken for identical answers.
(test.py itself now uses inpoly2 via rings_to_node_edge; the matplotlib Path below is
kept here only as the "before" baseline for this comparison.)

Run:  python bench_inpoly.py
"""

import time

import numpy as np
import healpy as hp

# Use a non-interactive backend before importing test.py (which pulls in pyplot
# with a Qt backend); we never show a figure here, only call contains_points.
import matplotlib
matplotlib.use("Agg")
import matplotlib.path as mpath

from inpoly import inpoly2
# reuse data loaders + the production (node, edge) builder from test.py
from test import read_shp, rings_to_node_edge, nside_for_resolution


def land_path(rings):
    """matplotlib compound Path of all land rings -- the method we are replacing.

    Each ring becomes a MOVETO + LINETOs subpath that auto-closes; contains_points
    then reports a point inside *any* subpath. Mirrors how test.py built its land
    mask before switching to inpoly, so the timing is a fair before/after test.
    """
    verts, codes = [], []
    for rlon, rlat in rings:
        ring = np.column_stack([rlon, rlat])
        if len(ring) == 0:
            continue
        c = np.full(len(ring), mpath.Path.LINETO, dtype=np.uint8)
        c[0] = mpath.Path.MOVETO                    # each ring auto-closes
        verts.append(ring)
        codes.append(c)
    return mpath.Path(np.concatenate(verts), np.concatenate(codes))


def cell_centers(nside):
    """HEALPix cell-center (lon, lat) in degrees, lon wrapped to [-180, 180]."""
    npix = hp.nside2npix(nside)
    lon, lat = hp.pix2ang(nside, np.arange(npix), lonlat=True)
    lon = (lon + 180.0) % 360.0 - 180.0
    return np.column_stack([lon, lat])


def timeit(fn, repeats=3, warmup=True):
    """Return (best_seconds, result): the fastest of `repeats` timed runs.

    `warmup` runs the function once untimed first -- worth it for inpoly2 (a
    compiled extension with a small first-call cost) but pure overhead for
    matplotlib's C kernel, which has no warm-up benefit and is slow enough that
    an extra full run is not worth paying for.
    """
    if warmup:
        fn()
    best = np.inf
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    return best, result


def main():
    print("Loading Natural Earth land polygons ...")
    rings = read_shp("land")
    path = land_path(rings)                         # matplotlib compound Path (old)
    node, edge = rings_to_node_edge(                # inpoly (node, edge) graph (new)
        np.column_stack([rlon, rlat]) for rlon, rlat in rings)
    print(f"  {len(rings):,} rings  ->  {len(node):,} vertices, "
          f"{len(edge):,} edges\n")

    # Increasing mesh resolution = more query points. 64 ~= 100 km base mesh.
    # matplotlib is O(points x edges) (no spatial index), so it grows ~linearly
    # with points and is the slow one; we cap at 128 to keep the run short.
    nsides = [16, 32, 64, 128]

    print(f"{'Nside':>6} {'points':>10} | {'mpl (s)':>10} {'inpoly (s)':>11} "
          f"{'speedup':>8} | {'disagree':>9}")
    print("-" * 64)

    for nside in nsides:
        pts = cell_centers(nside)

        # matplotlib has no warm-up benefit and is slow -> fewer, untimed-free runs.
        t_mpl, in_mpl = timeit(lambda: path.contains_points(pts),
                               repeats=2, warmup=False)
        t_inp, (in_inp, _on) = timeit(lambda: inpoly2(pts, node, edge),
                                      repeats=5, warmup=True)

        disagree = int(np.count_nonzero(in_mpl != in_inp))
        speed = t_mpl / t_inp if t_inp > 0 else float("nan")
        print(f"{nside:>6} {len(pts):>10,} | {t_mpl:>10.4f} {t_inp:>11.4f} "
              f"{speed:>7.1f}x | {disagree:>9,}")

    print("\n(speedup > 1 means inpoly is faster; it widens with point count because")
    print(" matplotlib scales O(points x edges) while inpoly uses a sorted sweep.")
    print(" 'disagree' counts points where the two methods differ -- expected at")
    print(" polygon holes, e.g. the Caspian Sea, which inpoly excludes as ocean but")
    print(" the compound Path counts as land.)")


if __name__ == "__main__":
    main()
