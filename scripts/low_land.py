"""Measure the land that lies below a higher sea level and connects to the sea.

Data:  Copernicus GLO-30 surface heights (ESA) and Copernicus Sentinel-2 images
Method: find today's open water in the image, then flood outward from it. Land counts only
       if it is below the chosen level AND joins the sea, a lagoon or a river mouth.
Limits: this is a height map, not a forecast. It has no tides, storm surge, sea walls,
       dikes or pumps. GLO-30 is a surface model, so roofs and trees look like high ground,
       and its height error is of the same order as the 1 m step. Read totals as a guide.
Needs: pip install numpy scipy opencv-python-headless pyproj rasterio matplotlib
       (and terra_geo.py, terra_map.py)

Run:   python low_land.py kochi
Saves  <name>_low_land.csv and <name>_low_land.tif (lowest level that floods each
       pixel) and <name>_low_land.png (map)
"""
import sys

import numpy as np
from scipy import ndimage as ndi

from terra_geo import Area, copernicus_dem, save_tif, sentinel2, water_index
from terra_map import area_map, nice

span = lambda years, months: [(y, m) for y in years for m in months]
DRY = span((2024, 2025, 2026), (1, 2, 12))

# name: lon, lat, size in km, months of clear weather
PLACES = {
    "kochi": (76.27, 9.93, 36, DRY),
    "mumbai": (72.92, 19.03, 44, DRY),
    "khulna": (89.45, 22.55, 60, DRY),
    "rotterdam": (4.35, 51.93, 46, span((2024, 2025, 2026), (4, 5, 6, 7, 8))),
    "kuttanad": (76.44, 9.45, 34, DRY),
    "jakarta": (106.83, -6.14, 36, span((2023, 2024, 2025), (5, 6, 7, 8, 9))),
    "alexandria": (30.05, 31.17, 62, span((2024, 2025), (5, 6, 7, 8, 9))),
    "venice": (12.33, 45.42, 40, span((2024, 2025), (5, 6, 7, 8, 9))),
}
# sun glare on the sea in the clearest images
GLARE = {"alexandria"}
LEVELS = np.arange(0.25, 2.01, 0.25)


def flood(height, water, pixel_km2, size_km):
    """Lowest level (m) at which each pixel joins the sea, or 99 if it never does."""
    # large bodies of water near sea level are the starting point; ponds and tanks are not
    label, _ = ndi.label(water & (height <= 1.5))
    size = np.bincount(label.ravel())
    size[0] = 0
    sea = np.isin(label, np.where(size * pixel_km2 > max(1.5, 0.004 * size_km ** 2))[0])
    smooth = ndi.median_filter(height, 3)
    level = np.full(height.shape, 99, "f4")
    for v in LEVELS[::-1]:
        parts, _ = ndi.label((smooth <= v) | sea)
        joined = np.unique(parts[sea])
        level[np.isin(parts, joined[joined > 0])] = v
    level[sea] = 0
    return level


def main(name):
    lon, lat, km, months = PLACES[name]
    area = Area(lon, lat, km)
    height = copernicus_dem(area)
    img, dates = sentinel2(area, months, bands=("B03", "B08"), max_cloud=25)
    index = water_index(img["B03"], img["B08"])
    water = index > 0.05
    # the height model sets the open sea to exactly 0: use that where the image has gaps,
    # and where the sun glares on the water so that the image misses it
    flat, _ = ndi.label(height == 0)
    size = np.bincount(flat.ravel()) * area.px ** 2
    size[0] = 0
    unseen = img["B03"] == 0
    if name in GLARE:
        unseen |= index > -0.15
    water |= (size[flat] > 2) & unseen
    level = flood(height, water, area.px ** 2, km)
    land = area.km2(~water)
    print(f"{name}: {land:,.0f} km2 of land in view, images {dates[0]} to {dates[-1]}")
    with open(f"{name}_low_land.csv", "w") as f:
        f.write("level_m,land_km2,share_percent\n")
        for v in LEVELS:
            a = area.km2((level <= v) & ~water)
            f.write(f"{v},{a:.1f},{100 * a / land:.1f}\n")
            print(f"  below {v:.2f} m: {a:8,.0f} km2  {100 * a / land:5.1f}%")
    save_tif(f"{name}_low_land.tif", level, area)
    step = np.where(water, 5, np.digitize(level, (0.5, 1, 1.5, 2), right=True) + 1)
    step[~water & (level > 2)] = 0
    area_map(f"{name}_low_land.png", step, area, f"Low land that joins the sea: {nice(name)}",
             "Copernicus GLO-30 (ESA), Copernicus Sentinel-2",
             {1: ("up to 0.5 m", "#7f1d1d"), 2: ("0.5 to 1 m", "#d1495b"), 3: ("1 to 1.5 m", "#f2a65a"),
              4: ("1.5 to 2 m", "#f7dc9c"), 5: ("open water today", "#8fb8d0")}, base=img["B03"])


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in PLACES:
        main(sys.argv[1])
    else:
        print(__doc__)
        print("Places:", ", ".join(PLACES))
