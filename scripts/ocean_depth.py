"""How much of the seafloor would be dry if the sea fell by a given depth?

Data:  Terrain Tiles (Mapzen, AWS open data). Sea floor depths come from ETOPO1 and GMRT.
Method: read the whole world, treat everything below 0 m as sea, and weight every row by
       the cosine of its latitude so that cells near the poles do not count too much.
Limits: a few land areas below sea level, such as the Dead Sea shore and parts of the
       Netherlands, are counted as sea here. They are far too small to change the totals.
Needs: pip install numpy opencv-python-headless pyproj matplotlib   (and terra_geo.py, terra_map.py)

Run:   python ocean_depth.py          about 38 km cells, 64 small downloads
       python ocean_depth.py 5        zoom 5, more detail, 1,024 downloads
Saves  ocean_depth.png, a world map of the depth steps
"""
import concurrent.futures as cf
import sys

import numpy as np

from terra_geo import terrain_tile
from terra_map import grid_map


def world(zoom):
    n = 1 << zoom
    with cf.ThreadPoolExecutor(16) as ex:
        t = list(ex.map(lambda a: terrain_tile(zoom, a[1], a[0]), [(y, x) for y in range(n) for x in range(n)]))
    return np.vstack([np.hstack(t[r * n:r * n + n]) for r in range(n)])


def depth_table(z, levels):
    """Mean depth and share of seafloor above each level. Rows are Web Mercator."""
    n = len(z)
    y = np.pi * (1 - 2 * (np.arange(n) + 0.5) / n)
    # ground area of a Web Mercator cell shrinks with the square of cos(latitude)
    w = (1 / np.cosh(y) ** 2)[:, None] * np.ones(z.shape[1])
    sea = z < 0
    total = w[sea].sum()
    return (-z[sea] * w[sea]).sum() / total, [w[sea & (z > -v)].sum() / total for v in levels]


if __name__ == "__main__":
    z = world(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
    levels = (120, 200, 1000, 2000, 3000, 4000, 5000, 6000)
    average, share = depth_table(z, levels)
    print(f"average depth of the sea: {average:,.0f} m")
    for v, s in zip(levels, share):
        print(f"sea {v:5,} m lower: {100 * s:5.1f}% of the seafloor is dry")
    n = len(z)
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (np.arange(n) + 0.5) / n))))
    lon = (np.arange(n) + 0.5) * 360 / n - 180
    grid_map("ocean_depth.png", np.where(z < 0, -z, np.nan), lat, lon, "How deep is the sea?",
             "Terrain Tiles (Mapzen), ETOPO1, GMRT", "Depth in metres. Each step dries out when the sea falls that far",
             levels, "Blues")
