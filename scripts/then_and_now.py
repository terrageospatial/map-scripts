"""Compare a place in the Landsat 5 years with today, and measure how its water changed.

Data:  Landsat 5 (USGS/NASA, Google public data) and Copernicus Sentinel-2 (AWS open data)
Method: open water is where NDWI = (green - near infrared) / (green + near infrared) is
       above 0. Both dates are read on the same equal-area grid, and only pixels with
       data on both dates count.
Limits: the two satellites see slightly different colours, and lakes change through the
       year, so a difference of a few percent means little.
Needs: pip install numpy opencv-python-headless pyproj rasterio matplotlib   (and terra_geo.py, terra_map.py)

Run:   python then_and_now.py mead
Saves  <name>_then.tif and <name>_now.tif (red, green, blue), <name>_water.tif
       (1 = then only, 2 = now only, 3 = both), the same three as PNG maps, and prints
       the areas
"""
import sys

import numpy as np

from terra_geo import Area, landsat5, save_tif, sentinel2, water_index
from terra_map import area_map, image_map, nice

years = lambda a, b: range(a, b + 1)
span = lambda ys, ms: [(y, m) for y in ys for m in ms]

# lon, lat, km; Landsat path/row, years, months; Sentinel-2 months; scenes to keep
PLACES = {
    "columbia": (-147.05, 61.12, 44, [(67, 17)], years(1985, 1990), (7, 8, 9), span((2024, 2025), (7, 8, 9)), 4),
    "mead": (-114.45, 36.25, 62, [(39, 35)], years(1998, 2000), (5, 6, 7, 8, 9), span((2026,), (5, 6, 7, 8, 9)), 3),
    "urmia": (45.45, 37.65, 150, [(169, 33), (169, 34), (168, 34)], years(1990, 1998), (7, 8, 9),
              span((2025,), (8, 9, 10)), 6),
    "sthelens": (-122.19, 46.24, 34, [(46, 28)], years(1984, 1987), (7, 8, 9), span((2024, 2025), (7, 8, 9)), 4),
    "dubai": (55.08, 25.10, 50, [(160, 42), (160, 43)], years(1985, 1995), range(1, 13),
              span((2025, 2026), (1, 2, 3, 11, 12)), 3),
    "vegas": (-115.16, 36.14, 52, [(39, 35)], years(1984, 1986), (5, 6, 7, 8, 9), span((2025, 2026), (5, 6)), 4),
    "bengaluru": (77.60, 12.97, 46, [(144, 51)], years(1988, 1994), (1, 2, 3, 12), span((2025, 2026), (1, 2)), 4),
    "deadsea": (35.48, 31.40, 92, [(174, 38), (174, 39)], years(1984, 1987), (5, 6, 7, 8, 9),
                span((2025, 2026), (5, 6, 7, 8)), 5),
    "poopo": (-67.05, -18.75, 110, [(233, 73), (233, 74)], years(1986, 1991), (4, 5, 6, 7, 8),
              span((2025,), (6, 7, 8, 9)), 3),
    "gorges": (110.95, 30.90, 60, [(125, 39), (125, 38)], years(1987, 2000), range(4, 11),
               span((2024, 2025), range(4, 12)), 3),
}
# the Dead Sea figure leaves out the evaporation ponds south of this latitude
NORTH_OF = {"deadsea": 31.30}


def compare(then, now, valid, pixel_km2):
    f = lambda m: float((m & valid).sum()) * pixel_km2
    return dict(before=f(then), after=f(now), water_to_land=f(then & ~now), land_to_water=f(~then & now))


def main(name):
    lon, lat, km, rows, ys, ms, months, keep = PLACES[name]
    area = Area(lon, lat, km)
    old, d0 = landsat5(area, rows, ys, ms, bands=(1, 2, 3, 4), keep=keep)
    new, d1 = sentinel2(area, months, bands=("B02", "B03", "B04", "B08"), keep=keep, max_cloud=20)
    then, now = water_index(old[2], old[4]) > 0, water_index(new["B03"], new["B08"]) > 0
    valid = (old[2] > 0) & (new["B03"] > 0)
    if name in NORTH_OF:
        valid &= area.ll()[1] > NORTH_OF[name]
    r = compare(then, now, valid, area.px ** 2)
    print(f"{name}: {d0[0]} to {d0[-1]} against {d1[0]} to {d1[-1]}")
    print(f"  water then {r['before']:,.0f} km2, now {r['after']:,.0f} km2 "
          f"({100 * (r['after'] / max(r['before'], 1e-9) - 1):+.0f}%)")
    print(f"  water that became land {r['water_to_land']:,.0f} km2, land that became water {r['land_to_water']:,.0f} km2")
    a, b = np.stack([old[3], old[2], old[1]]), np.stack([new["B04"], new["B03"], new["B02"]])
    water = ((then * 1 + now * 2) * valid).astype("u1")
    save_tif(name + "_then.tif", a, area)
    save_tif(name + "_now.tif", b, area)
    save_tif(name + "_water.tif", water, area)
    first = d0[0][:4] if d0[0][:4] == d0[-1][:4] else f"{d0[0][:4]} to {d0[-1][:4]}"
    image_map(name + "_then.png", a, area, f"{nice(name)}, {first}", "Landsat 5, USGS/NASA")
    image_map(name + "_now.png", b, area, f"{nice(name)}, {d1[-1][:4]}", "Copernicus Sentinel-2")
    area_map(name + "_water.png", water, area, f"Water then and now: {nice(name)}", "Landsat 5, Copernicus Sentinel-2",
             {3: ("water on both dates", "#2b6ca3"), 1: ("water that became land", "#d95f0e"),
              2: ("land that became water", "#35b8b0")}, base=new["B04"])


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in PLACES:
        main(sys.argv[1])
    else:
        print(__doc__)
        print("Places:", ", ".join(PLACES))
