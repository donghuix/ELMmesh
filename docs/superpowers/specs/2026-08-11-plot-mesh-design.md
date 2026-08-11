# plot_mesh.py: interactive mesh visualization

Date: 2026-08-11
Status: approved

## Motivation

`generate_mesh.py --plot` renders diagnostic figures via `hp.mollview`/
`hp.gnomview` + full-array scatter, and is explicitly capped at 5M cells
(`PLOT_MAX_NPIX`) because a full-resolution global plot is infeasible above
that — a `--target-km 1` or `--target-km 2` mesh has hundreds of millions of
active cells. There's currently no way to visually inspect a high-resolution
mesh at all.

## Goal

A standalone `plot_mesh.py` that opens an interactive window on an existing
SCRIP `.nc` file (as written by `generate_mesh.py`): a coarse, boundary-only
overview of the whole globe; click a tile to zoom into it and see its actual
fine-resolution cells filled in with a land color. Must stay responsive at
100M+ active cells.

## Decisions

- **Data source**: reads an existing SCRIP `.nc` file (not a live recompute
  from `--target-km`/`--buf-km`). Works on any mesh already generated;
  doesn't re-pay mask computation cost.
- **Projection**: plain equirectangular (lon/lat) axes, matplotlib + the
  `pyqt` backend already in `environments.yml`. Click coordinates map
  directly to lon/lat; no reverse-projection math, unlike `mollview`/
  `gnomview`. Trade-off: polar shape distortion, accepted for simplicity.
- **Cell coloring**: single solid color for all active (domain) cells. The
  SCRIP file currently has no land-vs-ice-shelf distinction (`grid_imask` is
  uniformly 1 for every active cell — see Prerequisite below); adding that
  distinction is deferred (see Future Work).
- **Coarse tile grid**: HEALPix `nside=16` (3,072 tiles globally, ~11.25°
  tiles at the equator) by default, overridable via `--coarse-nside`.
- **Navigation**: `b` or `Esc` returns from the zoomed tile to the overview.

## Prerequisite fix: `write_scrip()` must record `nside`

`write_scrip()` (`healpix_utils.py`) currently writes `grid_size` but never
the mesh's `nside` itself — nothing in the file lets a reader turn
`healpix_id` values back into a quadtree without already knowing the
resolution. Add a `ds.nside = nside` global attribute.

Files already generated before this change (the two currently in the repo)
won't have this attribute. `plot_mesh.py` must fail with a clear message
("regenerate the mesh, or pass --nside N") rather than guessing, and accept
an optional `--nside` override for such files.

## Key algorithm: contiguous ranges via NESTED ordering

`write_scrip()` writes rows via `np.flatnonzero(mask)` over a NESTED-ordered
boolean array of length `npix`, so **file rows are already sorted by
ascending `healpix_id`**. Under NESTED ordering, at a coarser `nside_c`, all
fine cells descending from coarse tile `t` occupy exactly the pixel-ID range

```
[t * 4^k, (t+1) * 4^k)   where k = log2(nside_fine / nside_c)
```

— a contiguous block. Combined with the sorted-rows property, each coarse
tile's fine cells are a **contiguous slice of file rows**, locatable with two
`np.searchsorted` calls against the in-memory `healpix_id` array. Consequences:

- The overview only ever loads the 1D `healpix_id` array (int32, a few
  hundred MB even at 1km — not the `(n,4)` corner arrays) to determine, via
  one vectorized `searchsorted` binning against the `coarse_npix + 1` tile
  boundaries, which coarse tiles have any active cells at all. Empty
  (ocean) tiles are skipped entirely — not drawn, not clickable.
- Zooming into a tile reads a **single contiguous slice** of
  `grid_corner_lat`/`grid_corner_lon` for that tile only — never the full
  mesh's corner arrays.

## Views & interaction

- **Overview**: boundary outlines (`hp.boundaries` at `--coarse-nside`) drawn
  only for non-empty tiles, lightly shaded so it's visually obvious which
  tiles have cells to explore. Antimeridian-crossing polygons handled with
  the same NaN-break technique used in `draw_boundaries`/`draw_coastline`.
- **Click** a shaded tile → binary-search its row range, read that slice's
  corners, redraw the window as a `PolyCollection` of the actual fine cells
  in one solid land color.
- **`b`/`Esc`** → clear zoomed axes, redraw overview.

## Error handling

- SCRIP file missing the `nside` attribute → explicit error naming the fix.
- A clicked tile with an unexpectedly large cell count (possible at 1km with
  a large `--coarse-nside`) falls back to a scatter-of-centers plot above a
  configurable threshold (default 300,000 cells) instead of full polygons,
  with a printed note — never hangs silently.

## Testing

The Qt event loop itself isn't meaningfully unit-testable, but the logic
behind it is pure and gets real tests against a small synthetic SCRIP file
(no display needed):
- coarse-tile membership binning (`searchsorted` against tile boundaries)
- the contiguous-range row lookup for a clicked tile
- antimeridian-safe polygon construction

Plus a manual interactive smoke test against a real generated mesh before
calling the feature done.

## Non-goals / future work

- Land vs. ice-shelf coloring: would need `write_scrip()` to carry a
  category field (e.g. `grid_imask` 1=land/2=ice-shelf) — deferred until
  actually needed.
- Recomputing mesh/mask on the fly (bypassing the SCRIP file) — not needed
  since the file already contains everything the viewer needs.
