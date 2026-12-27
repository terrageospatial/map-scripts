"""Measure tree cover loss from 2001 to 2025 for any place on Earth.

Data:  Hansen/UMD/Google/USGS/NASA Global Forest Change v1.13 (Landsat, 30 m)
       https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13/download.html
Method: a pixel is forest when it had 30% tree cover or more in 2000. Every pixel has
       the year in which that cover was lost, if it was. Loss means any loss, including
       logging and fire, and does not subtract trees that grew back.
Needs: pip install numpy opencv-python-headless pyproj rasterio matplotlib   (and terra_geo.py, terra_map.py)

Run:   python forest_loss.py riau
       python forest_loss.py 101.75 -0.15 70 my_area      any lon, lat, size in km, name

Saves <name>.csv (loss per year), <name>.tif (year of loss, for QGIS) and <name>.png (map).
"""
import sys

import numpy as np

from terra_geo import Area, read_warped, save_tif
from terra_map import area_map, nice

BASE = "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13/Hansen_GFC-2025-v1.13_"

# name: lon, lat, size in km. Rondonia and Xingu use a smaller view than our articles do,
# so their totals differ from the figures there.
PLACES = {
    "riau": (101.75, -0.15, 70),
    "kalimantan": (112.60, -2.35, 80),
    "chaco": (-60.55, -22.35, 90),
    "cambodia": (105.55, 12.75, 80),
    "madagascar": (49.45, -15.55, 70),
    "santacruz": (-62.35, -16.75, 110),
    "arunachal": (93.68, 27.10, 70),
    "rondonia": (-63.05, -10.0, 200),
    "xingu": (-53.10, -11.45, 400),
}


def layer(kind, area):
    """Read one Hansen layer. The files are 10 x 10 degree tiles named by their north-west corner."""
    lo, la = area.ll()
    step = max(1, area.ny // 32)
    corner = lambda v: int(np.floor(v / 10) * 10)
    pts = list(zip(lo[::step, ::step].ravel(), la[::step, ::step].ravel()))
    pts += [(lo[i, j], la[i, j]) for i in (0, -1) for j in (0, -1)]
    out = np.full((area.ny, area.nx), 255, "u1")
    for north, west in sorted({(corner(b) + 10, corner(a)) for a, b in pts}):
        name = f"{kind}_{abs(north):02d}{'N' if north >= 0 else 'S'}_{abs(west):03d}{'E' if west >= 0 else 'W'}"
        out = np.where(out == 255, read_warped(BASE + name + ".tif", area, "nearest", nodata=255), out)
    return np.where(out == 255, 0, out).astype("u1")


def measure(cover, year, mask, pixel_km2):
    """Forest in 2000 and loss per year, both in km2."""
    forest = (cover >= 30) & (mask == 1)
    count = np.bincount(year[forest], minlength=26)
    return forest.sum() * pixel_km2, count[1:26] * pixel_km2, np.where(forest, year, 0).astype("u1")


def main(name, lon, lat, km):
    area = Area(lon, lat, km)
    cover, year, mask = (layer(k, area) for k in ("treecover2000", "lossyear", "datamask"))
    forest, loss, lost_in = measure(cover, year, mask, area.px ** 2)
    print(f"{name}: forest in 2000 {forest:,.0f} km2, lost by 2025 {loss.sum():,.0f} km2 "
          f"({100 * loss.sum() / forest:.0f}%), worst year {2001 + int(loss.argmax())}")
    with open(name + ".csv", "w") as f:
        f.write("year,loss_km2,total_km2\n")
        for i, (a, b) in enumerate(zip(loss, loss.cumsum())):
            f.write(f"{2001 + i},{a:.1f},{b:.1f}\n")
    save_tif(name + ".tif", lost_in, area)
    step = np.where((cover >= 30) & (mask == 1), 1 + np.digitize(lost_in, (1, 9, 17)), 0)
    step[mask == 2] = 5
    area_map(name + ".png", step, area, f"Tree cover loss, 2001 to 2025: {nice(name)}", "Hansen/UMD/Google/USGS/NASA",
             {1: ("forest still standing", "#2f6b46"), 2: ("lost 2001-2008", "#fdcb6e"), 3: ("lost 2009-2016", "#f0803c"),
              4: ("lost 2017-2025", "#a8201a"), 5: ("water", "#8fb8d0")})


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in PLACES:
        main(sys.argv[1], *PLACES[sys.argv[1]])
    elif len(sys.argv) == 5:
        main(sys.argv[4], *map(float, sys.argv[1:4]))
    else:
        print(__doc__)
        print("Places:", ", ".join(PLACES))
