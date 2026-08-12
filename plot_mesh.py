"""Interactive viewer for a SCRIP mesh file: coarse boundary-only overview,
click a tile to zoom into its actual fine cells. Stays responsive at 100M+
active cells -- see mesh_view.py's module docstring for why (contiguous
row ranges per coarse tile via HEALPix NESTED ordering).

Usage:
    python plot_mesh.py SCRIPgrid_land_domain_1km_50km.nc
    python plot_mesh.py old_mesh.nc --nside 4096   # file predates the
                                                     # write_scrip() nside fix
"""
import argparse

import healpy as hp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

from healpix_utils import cell_vertices, draw_coastline, read_shp
import mesh_view

LAND_COLOR = "seagreen"
COASTLINE_COLOR = "k"          # neutral reference layer; must not compete
COASTLINE_LW = 0.4             # with the mesh, which is the actual subject
TILE_EDGE_COLOR = "0.4"        # same grey in both views, so a tile outline
OVERVIEW_EDGE_LW = 0.5         # reads as the same thing after zooming in;
ZOOM_EDGE_LW = 1.2             # dashed when zoomed to separate it from the
DEFAULT_COARSE_NSIDE = 16      # solid black coastline
DEFAULT_MAX_FILL_CELLS = 300_000


class MeshViewer:
    """Owns one matplotlib figure/axes and the overview<->zoom state machine.

    Handlers (`on_click`, `on_key`) are plain methods taking event-like
    objects (only `.inaxes`/`.xdata`/`.ydata` or `.key` are read), so they
    work identically whether wired to real matplotlib events or called
    directly with synthetic ones in tests.
    """

    def __init__(self, nc_path, coarse_nside=DEFAULT_COARSE_NSIDE,
                 nside_override=None, max_fill_cells=DEFAULT_MAX_FILL_CELLS):
        self.nc_path = nc_path
        self.coarse_nside = coarse_nside
        self.max_fill_cells = max_fill_cells
        self.mesh_nside, self.healpix_id = mesh_view.load_mesh_index(
            nc_path, nside_override)
        # A coarse grid finer than the mesh itself has no meaning here, and
        # coarse_tile_index()'s k exponent would go negative and silently
        # yield an empty overview -- fail loudly instead.
        if self.coarse_nside > self.mesh_nside:
            raise ValueError(
                f"--coarse-nside {self.coarse_nside} is finer than the mesh's "
                f"own nside {self.mesh_nside}; pass a smaller --coarse-nside")
        self.tile_ids, self.row_start, self.row_end = mesh_view.coarse_tile_index(
            self.healpix_id, self.mesh_nside, self.coarse_nside)
        self.coastline = self._load_coastline()

        self.fig, self.ax = plt.subplots(figsize=(12, 6))
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.state = "overview"
        self.draw_overview()

    @staticmethod
    def _load_coastline():
        """Natural Earth coastline segments, or None if unavailable.

        Read once per viewer and reused by both views. The coastline is a
        geographic reference layer, not the subject, so a failed download
        (no cached data/ directory and no network) degrades to drawing the
        mesh without it rather than refusing to open the file at all.
        """
        try:
            return read_shp("coastline")
        except Exception as e:                    # download / parse failure
            print(f"  note: coastline unavailable ({e}); drawing mesh only")
            return None

    def _draw_coastline(self):
        """Overlay the coastline on the current axes, if it loaded.

        Called last by both views so it sits on top of the mesh fill, and
        called on every redraw because ax.clear() removes all artists.

        The full global segment list is passed in both views rather than
        pre-clipping to the zoomed extent: matplotlib clips to the axes
        anyway, and draw_coastline's jump detection is median-based, so
        feeding it a subset would shift that threshold and could render the
        same coastline differently between the two views.
        """
        if self.coastline is None:
            return
        # draw_coastline() targets plt.gca(); make sure that's OUR axes, not
        # whichever figure pyplot happens to consider current.
        plt.sca(self.ax)
        # Absolute cut threshold, not draw_coastline's median-relative
        # default: these are plain lon/lat axes, where the relative rule
        # deletes ~8,000 legitimate coastline links (its threshold, ~0.18 deg,
        # falls inside Natural Earth's normal 0-0.50 deg spread). Harmless at
        # world scale, but it shreds the coastline once zoomed into a tile.
        # 180 deg cuts only a genuine antimeridian wrap.
        draw_coastline(self.coastline, color=COASTLINE_COLOR,
                        lw=COASTLINE_LW, max_jump_deg=180.0)

    def draw_overview(self):
        self.ax.clear()
        # Light shading so it's visually obvious at a glance which tiles
        # have cells at all -- reuses cell_polygons() (built for fine
        # cells in draw_zoom) since a coarse tile's 4 corners work exactly
        # the same way.
        tile_lon, tile_lat = cell_vertices(self.coarse_nside,
                                            pixels=self.tile_ids, nest=True,
                                            lonlat=True)
        polys = mesh_view.cell_polygons(tile_lon, tile_lat)
        self.ax.add_collection(
            PolyCollection(polys, facecolor=LAND_COLOR, alpha=0.3,
                            edgecolor="none"))
        # Crisp outlines on top of the shading.
        x, y = mesh_view.coarse_tile_outline_lines(self.coarse_nside,
                                                     self.tile_ids)
        self.ax.plot(x, y, "-", color=TILE_EDGE_COLOR, lw=OVERVIEW_EDGE_LW)
        self._draw_coastline()
        self.ax.set_xlim(-180, 180)
        self.ax.set_ylim(-90, 90)
        self.ax.set_xlabel("longitude [deg]")
        self.ax.set_ylabel("latitude [deg]")
        self.ax.set_title(f"{len(self.tile_ids):,} tiles with cells -- "
                           "click one to zoom in")
        self.state = "overview"
        self.fig.canvas.draw_idle()

    def tile_at(self, lon, lat):
        """Coarse tile id + its position in self.tile_ids at (lon, lat), or
        (None, None) if that tile has no active cells (not clickable)."""
        vec = hp.ang2vec(lon, lat, lonlat=True)
        pix = int(hp.vec2pix(self.coarse_nside, *vec, nest=True))
        pos = int(self.tile_ids.searchsorted(pix))
        if pos < len(self.tile_ids) and self.tile_ids[pos] == pix:
            return pix, pos
        return None, None

    def draw_zoom(self, tile_id, pos):
        self.ax.clear()
        r0, r1 = int(self.row_start[pos]), int(self.row_end[pos])
        n = r1 - r0

        if n > self.max_fill_cells:
            lon, lat = mesh_view.read_cell_centers(self.nc_path, r0, r1)
            self.ax.scatter(lon, lat, s=1, color=LAND_COLOR)
            self.ax.set_title(f"tile {tile_id}: {n:,} cells (showing "
                               "centers -- too many to fill)")
        else:
            corner_lon, corner_lat = mesh_view.read_cell_corners(
                self.nc_path, r0, r1)
            polys = mesh_view.cell_polygons(corner_lon, corner_lat)
            self.ax.add_collection(
                PolyCollection(polys, facecolor=LAND_COLOR, edgecolor="none"))
            self.ax.set_title(f"tile {tile_id}: {n:,} cells")

        self._draw_coastline()

        # Frame the tile being shown, and derive the axis limits from that
        # same outline so the two can't drift apart. Dashed to read as the
        # tile boundary rather than another coastline. coarse_tile_outline_lines
        # applies the wrap/unwrap normalisation internally, so this matches
        # exactly what the overview drew for this tile.
        edge_x, edge_y = mesh_view.coarse_tile_outline_lines(self.coarse_nside,
                                                               [tile_id])
        self.ax.plot(edge_x, edge_y, "--", color=TILE_EDGE_COLOR,
                      lw=ZOOM_EDGE_LW)
        lon_lo, lon_hi = np.nanmin(edge_x), np.nanmax(edge_x)
        lat_lo, lat_hi = np.nanmin(edge_y), np.nanmax(edge_y)
        pad_lon = (lon_hi - lon_lo) * 0.05 + 0.01
        pad_lat = (lat_hi - lat_lo) * 0.05 + 0.01
        self.ax.set_xlim(lon_lo - pad_lon, lon_hi + pad_lon)
        self.ax.set_ylim(lat_lo - pad_lat, lat_hi + pad_lat)
        self.ax.set_xlabel("longitude [deg]")
        self.ax.set_ylabel("latitude [deg]")
        self.state = "zoom"
        self.fig.canvas.draw_idle()

    def on_click(self, event):
        if self.state != "overview" or event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        tile_id, pos = self.tile_at(event.xdata, event.ydata)
        if tile_id is not None:
            self.draw_zoom(tile_id, pos)

    def on_key(self, event):
        if event.key in ("b", "escape") and self.state == "zoom":
            self.draw_overview()


def main():
    parser = argparse.ArgumentParser(
        description="Interactively visualize a SCRIP mesh file.")
    parser.add_argument("nc_path", help="SCRIP NetCDF file, as written by "
                         "generate_mesh.py")
    parser.add_argument("--coarse-nside", type=int,
                         default=DEFAULT_COARSE_NSIDE,
                         help=f"overview tile grid resolution "
                              f"(default: {DEFAULT_COARSE_NSIDE})")
    parser.add_argument("--nside", type=int, default=None,
                         help="override the mesh's nside, for files written "
                              "before write_scrip() recorded it")
    parser.add_argument("--max-fill-cells", type=int,
                         default=DEFAULT_MAX_FILL_CELLS,
                         help="tiles with more active cells than this show "
                              f"centers instead of filled polygons "
                              f"(default: {DEFAULT_MAX_FILL_CELLS:,})")
    args = parser.parse_args()

    # Keep the viewer bound to a name for as long as the window is up.
    # matplotlib's CallbackRegistry holds bound methods as weak references,
    # so an unreferenced MeshViewer is garbage collected immediately and its
    # click/key handlers are silently dropped -- the figure still draws (pyplot
    # holds figures strongly) but ignores every event. Do not "clean up" this
    # apparently unused variable.
    viewer = MeshViewer(args.nc_path, coarse_nside=args.coarse_nside,
                        nside_override=args.nside,
                        max_fill_cells=args.max_fill_cells)
    plt.show()
    return viewer


if __name__ == "__main__":
    main()
