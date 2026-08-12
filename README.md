# ELMmesh

Build a **global [HEALPix](https://healpix.jpl.nasa.gov/) mesh** with a land / ice-shelf / coastal-buffer mask and export it as a [SCRIP](https://earthsystemmodeling.org/docs/release/latest/ESMF_refdoc/node3.html#SECTION03028100000000000000)-format NetCDF grid, ready to use as a land-model (e.g. E3SM/ELM) domain.

HEALPix (Hierarchical Equal Area isoLatitude Pixelization) tiles the sphere into pixels of *exactly* equal area, controlled by a single power-of-two parameter `Nside`:

```
Npix     = 12 * Nside^2      # total pixels
pix_area = 4*pi / Npix       # steradians, identical for every pixel
resol    = sqrt(pix_area)    # characteristic linear size (rad)
```

On Earth (R = 6371 km) the linear pixel size is roughly `L ≈ 6519 / Nside` km, so `Nside = 64` gives ~102 km (closest power of two to a 100 km target). Pixels use **RING** ordering for spherical-harmonic-friendly sweeps and **NESTED** ordering for neighbor lookups; masks and the SCRIP output default to NESTED.

## Installation

```bash
conda env create -f environments.yml
conda activate elmmesh
```

Key dependencies: `healpy`, `numpy`, `matplotlib`, `pyshp`, `inpoly`, `shapely`, `pyproj`, `netcdf4`.

## Quick start

```bash
# Global 100 km mesh with a 50 km coastal/ice-shelf buffer (defaults)
python generate_mesh.py

# Custom resolution and buffer
python generate_mesh.py --target-km 10 --buf-km 50

# High-resolution mesh (Nside 4096, ~200 M cells) — memory-safe write
python generate_mesh.py --target-km 1 --buf-km 50

# Render diagnostic figures too (off by default; coarse meshes only)
python generate_mesh.py --target-km 100 --plot

# Write an uncompressed file (e.g. for a classic NetCDF-3 consumer)
python generate_mesh.py --target-km 10 --no-compress
```

This downloads the required [Natural Earth](https://www.naturalearthdata.com/) 10 m layers into `data/` on first run, prints mesh statistics, and writes `SCRIPgrid_land_domain_<target>km_<buf>km.nc`. Diagnostic figures (Mollweide + gnomonic mask, and the raw land/ice rings over the selected cells) are **off by default** — pass `--plot` to render them; plotting is automatically skipped for meshes larger than 5 M cells, which are too large to visualize.

### Visualizing a mesh

`generate_mesh.py --plot` is capped at 5 M cells -- infeasible above that.
For any resolution, including `--target-km 1`/`2` (100M+ cells),
`plot_mesh.py` opens an interactive window on the SCRIP file: a coarse,
boundary-only overview you click to zoom into a tile's actual cells.

```bash
python plot_mesh.py SCRIPgrid_land_domain_10km_50km.nc

# Coarser/finer overview tile grid (default nside=16, 3072 tiles)
python plot_mesh.py SCRIPgrid_land_domain_1km_50km.nc --coarse-nside 32

# File written before write_scrip() recorded `nside` (see above)
python plot_mesh.py old_mesh.nc --nside 4096
```

Click a tile to zoom in; press `b` or `Esc` to go back to the overview.
Tiles are read as a contiguous slice of the file (via HEALPix NESTED
ordering), so zooming in never loads the rest of the mesh.

Both views overlay the Natural Earth coastline for geographic reference —
in the zoomed view this makes the coastal buffer visible directly, as mask
cells extending offshore from the shoreline. If the coastline data is
missing and can't be downloaded, the viewer says so and draws the mesh
without it.

### High-resolution meshes

`write_scrip` **streams** cell centers/corners to disk in chunks (`chunk=2,000,000` cells per pass by default) instead of building every cell's geometry up front. The full-resolution `(n, 3, 4)` corner arrays are never all in memory at once, so peak RAM stays roughly constant regardless of mesh size. This is what makes fine meshes feasible: `--target-km 1` (Nside 4096, ~200 M cells, ~69 M active) previously exhausted memory and was OOM-killed during the NetCDF write. The chunked write does **not** change the file — the output is byte-for-byte identical to a single-pass write.

The output is **zlib-compressed by default** (NetCDF-4 chunked storage), which greatly shrinks the file at high resolution — the constant `grid_imask` / `grid_area` compress to almost nothing. This requires a NetCDF-4-capable reader (ESMF, `ncremap`, xarray all handle it). Pass `--no-compress` (or `write_scrip(..., compress=False)`) for an uncompressed file when a downstream tool needs classic NetCDF-3.

## Repository layout

| File                                    | Purpose                                                                                                                   |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| [`healpix_utils.py`](healpix_utils.py) | Core library — mesh sizing, data download, land/coast masking, plotting, SCRIP export.                                   |
| [`generate_mesh.py`](generate_mesh.py) | End-to-end demo/driver that ties the utilities together (CLI).                                                            |
| [`plot_mesh.py`](plot_mesh.py)         | Interactive viewer for a SCRIP mesh file: coarse overview, click a tile to zoom in.                                       |
| [`mesh_view.py`](mesh_view.py)         | Logic behind `plot_mesh.py` (SCRIP reading, HEALPix quadtree binning, polygon construction) -- no GUI code, unit-tested.  |
| [`bench_inpoly.py`](bench_inpoly.py)   | Benchmark:`inpoly2` vs `matplotlib` point-in-polygon for the land mask.                                               |
| [`environments.yml`](environments.yml) | Conda environment specification.                                                                                          |
| `data/`                               | Auto-downloaded Natural Earth shapefiles (`ne_10m_land`, `ne_10m_coastline`, `ne_10m_antarctic_ice_shelves_polys`). |

## Function reference

### `healpix_utils.py`

The core library. Functions group into four stages: **sizing**, **data loading**, **masking**, and **output/plotting**.

#### Mesh sizing & description

**`nside_for_resolution(target_km, radius_km=R_EARTH_KM)`**
Return the power-of-two `Nside` whose pixel size is closest to `target_km`. Searches `Nside = 1 … ~500k`.

**`describe(nside, nest=True, radius_km=R_EARTH_KM)`**
Print the mesh's `Nside`, cell count, pixel size (km) and area (km²), and ordering; return `Npix`.

#### Data loading

**`download_ne_physical(layer, data_dir=DATA_DIR)`**
Download and unzip a Natural Earth 10 m physical `layer` if missing, returning the extracted `.shp` path. Skips the download when the file already exists; tries each mirror in order and spoofs a browser user-agent (the server rejects the default `urllib` one).

**`read_polygon_rings(shp_path)`**
Parse a shapefile into a list of `(lon, lat)` ring arrays in degrees (`lon ∈ [-180, 180]`). Multi-part shapes (e.g. a polygon plus its holes) are split into separate rings.

**`read_shp(layer)`**
Convenience wrapper: `download_ne_physical` + `read_polygon_rings`. Typical layers: `"coastline"` (polylines), `"land"` (polygon rings), `"antarctic_ice_shelves_polys"` (floating ice shelves absent from the `land` layer).

#### Masking

**`rings_to_node_edge(rings)`**
Build [`inpoly2`](https://github.com/dengwirda/inpoly-python)'s `(node, edge)` graph from an iterable of `(N, 2)` ring vertices. Stacks all vertices into one `node` array plus `i→i+1` `edge` pairs wrapping each ring closed; drops repeated closing vertices and skips rings with < 3 distinct vertices. Merging every ring into one graph lets `inpoly2`'s even-odd rule subtract nested holes (e.g. the Caspian Sea) in a single call.

**`land_mask(nside, rings=None, buffer_km=0.0, nest=True)`**
Binary land/ocean mask (boolean array of length `Npix`, `True` = land) for every HEALPix cell.

- `rings` defaults to `read_shp("land")`; healpy `[0, 360)` center longitudes are wrapped to `[-180, 180]` to match the polygons.
- `buffer_km = 0` (default): a cell is land when its **center** falls inside the rings (fast `inpoly2` point-in-polygon on one merged graph).
- `buffer_km > 0`: land if the center is inside the rings **or** within that distance of any ring boundary. The coastal strip is computed by buffering each ring boundary line in its own Azimuthal Equidistant (AEQD) CRS for metric accuracy, then OR-accumulating results.

#### Output

**`cell_vertices(nside, pixels=None, nest=True, lonlat=True)`**
Return the 4 corner coordinates of HEALPix cells, each shaped `(Ncell, 4)`, counterclockwise as seen from outside the sphere (the order SCRIP/UGRID expect). Returns `(lon, lat)` in degrees, or `(theta, phi)` in radians with `lonlat=False`.

**`write_scrip(nside, mask, filename, nest=True, description="", author="", chunk=2_000_000, compress=True)`**
Write a SCRIP-format NetCDF grid of the active cells (`mask == True`). `grid_size = mask.sum()`; writes center/corner lon-lat, per-cell area, an all-ones `grid_imask`, and the source `healpix_id` per cell. `nest` must match the ordering used to build `mask`.

- `chunk`: cells whose centers/corners are computed and written per pass. The geometry is streamed to disk in slices so the `(n, 3, 4)` corner arrays are never all in memory — peak RAM stays ~`O(chunk)` regardless of mesh size (essential above Nside 4096, where a single-shot write needs tens of GB and gets OOM-killed). Does **not** change the on-disk layout: the file is byte-for-byte identical to a single-pass write.
- `compress` (default `True`): store the per-cell variables with NetCDF-4 chunked storage + zlib (much smaller files at high resolution). NetCDF-4-only; set `False` for classic NetCDF-3 consumers.

#### Plotting

**`draw_boundaries(nside, pixels=None, step=4, jump_factor=10.0, **kwargs)`**
Overlay HEALPix cell edges on the active healpy projection. Call *after* `hp.mollview` / `hp.gnomview`. Projects corners to map x/y itself (healpy's `projplot` crashes on NaN), inserting NaN breaks in projected space; segments straddling the ±180° meridian are cut when longer than `jump_factor ×` the median.

**`draw_coastline(segments=None, jump_factor=10.0, **kwargs)`**
Overlay coastline polylines on the active healpy (or plain lon/lat) axes. `segments` defaults to `read_shp("coastline")`. Same NaN-in-projected-space trick as `draw_boundaries` to avoid antimeridian wrap-around artifacts.

**`show_ordering(nside=2)`**
Explanatory figure of HEALPix pixel numbering: RING ordering "unrolled" to lon × lat (top), and the same cells on the sphere labeled RING vs NESTED (bottom).

### `generate_mesh.py`

**`main(target_km=100.0, buf_km=50.0, plot=False, compress=True)`**
End-to-end driver: load coastline / land / ice-shelf rings, pick `Nside` for `target_km`, compute buffered land and ice-shelf masks, combine them into the domain, and write the SCRIP file (zlib-compressed unless `compress=False`). Diagnostic figures are rendered only when `plot=True` **and** the mesh is ≤ 5 M cells (they build full-`Npix` arrays and draw every cell, infeasible for fine meshes). Run as a script with `--target-km`, `--buf-km`, `--plot`, and `--compress` / `--no-compress` options.

### `bench_inpoly.py`

Benchmarks `inpoly.inpoly2` against `matplotlib.path.Path.contains_points` for the land-mask point-in-polygon test across increasing mesh resolutions, and reports how often the two disagree (they differ at polygon holes — `inpoly2` uses an even-odd rule that subtracts holes; the compound `Path` does not).

**`land_path(rings)`** — matplotlib compound `Path` of all land rings (the "before" baseline).
**`cell_centers(nside)`** — HEALPix cell-center `(lon, lat)` in degrees, lon wrapped to `[-180, 180]`.
**`timeit(fn, repeats=3, warmup=True)`** — return `(best_seconds, result)`, the fastest of `repeats` timed runs, with an optional untimed warm-up.
**`main()`** — run the comparison and print a timing/speedup/disagreement table.

Run with `python bench_inpoly.py`.

## Output: SCRIP grid file

`write_scrip` produces a NetCDF file with the standard SCRIP variables:

| Variable                                  | Dims               | Description                         |
| ----------------------------------------- | ------------------ | ----------------------------------- |
| `grid_dims`                             | `(grid_rank,)`   | Number of active cells              |
| `grid_center_lat` / `grid_center_lon` | `(grid_size,)`   | Cell-center coordinates (degrees)   |
| `grid_corner_lat` / `grid_corner_lon` | `(grid_size, 4)` | Cell-corner coordinates (degrees)   |
| `grid_imask`                            | `(grid_size,)`   | Active-cell mask (all 1)            |
| `grid_area`                             | `(grid_size,)`   | Cell area (steradians)              |
| `healpix_id`                            | `(grid_size,)`   | Source HEALPix pixel index (NESTED) |

Global attributes: `description`, `author`, and `nside` (the mesh's HEALPix
`Nside` -- read by `plot_mesh.py` to interpret `healpix_id` as a quadtree;
files written before this attribute was added need `plot_mesh.py --nside N`).
