"""Mangroves, climate zones and the Aral Sea: counting classes in ready-made maps.

Data:  ESA WorldCover 2021 v200, 10 m, CC BY 4.0, https://esa-worldcover.org
       Koppen-Geiger maps, Beck et al. (2023), CC BY 4.0, https://www.gloh2o.org/koppen/
       Global Surface Water v1.4, EC JRC/Google, https://global-surface-water.appspot.com
Needs: pip install numpy rasterio geopandas matplotlib   (and terra_map.py)

Run:   python land_and_water.py mangroves
       python land_and_water.py climate  1901_1930.tif  2071_2099_ssp245.tif
       python land_and_water.py aral     transitions_50E_50N.tif transitions_60E_50N.tif  ne_10m_lakes_historic.zip

"mangroves" reads WorldCover straight from its public archive. For the other two, download
the files from the pages above and give their paths. For "climate" use the 0.1 degree maps.
Every command prints the areas and saves a PNG map.
"""
import sys

import numpy as np

from terra_map import ZONES, classes_grid, grid_map

EARTH_KM = 6371.007
WORLDCOVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"


def row_km2(lat, step):
    """Area of one cell of step x step degrees at each latitude."""
    return np.radians(step) ** 2 * EARTH_KM ** 2 * np.cos(np.radians(lat))


def class_area(a, lat, step, n=256):
    """km2 of each class number in a latitude and longitude grid."""
    out = np.zeros(n)
    for row, km2 in zip(a, row_km2(lat, step)):
        out += np.bincount(row, minlength=n)[:n] * km2
    return out


def mangroves(west=88.564, south=21.0, east=90.136, north=23.127):
    """The part of the Sundarbans in view: class 95 is mangrove."""
    import rasterio
    from rasterio.windows import from_bounds
    total, parts = np.zeros(256), []
    for tile, a, b in (("N21E087", west, 90.0), ("N21E090", 90.0, east)):
        with rasterio.open("/vsicurl/" + WORLDCOVER.format(tile)) as d:
            w = from_bounds(a, south, b, north, d.transform).round_lengths().round_offsets()
            v = d.read(1, window=w)
            step = d.transform.a
        total += class_area(v, north - (np.arange(len(v)) + 0.5) * step, step)
        parts.append(v[::10, ::10])
    for code, name in ((95, "mangrove"), (40, "cropland"), (50, "built-up"), (80, "water")):
        print(f"{name:9} {total[code]:8,.0f} km2")
    classes_grid("mangroves.png", np.hstack(parts), (west, east, south, north),
                 {95: ("mangrove", "#1b6e4b"), 40: ("cropland", "#e8cf7a"), 50: ("built-up", "#c0392b"),
                  10: ("other trees", "#93c08b"), 80: ("water", "#8fb8d0")}, "Mangroves of the Sundarbans, 2021",
                 "ESA WorldCover 2021 v200 (CC BY 4.0)")


# the 30 climate codes in five main groups: tropical, arid, temperate, cold, polar
GROUP = np.zeros(256, int)
for i, (a, b) in enumerate(((1, 3), (4, 7), (8, 16), (17, 28), (29, 30)), 1):
    GROUP[a:b + 1] = i


def compare_climate(old, new):
    """Share of land in each main group on both maps, and the share of land that changes."""
    lat = 90 - (np.arange(len(old)) + 0.5) * 180 / len(old)
    w = np.cos(np.radians(lat))[:, None] * (lat > -60)[:, None] * np.ones(old.shape[1])
    a, b = GROUP[old], GROUP[new]
    share = lambda k: 100 * np.bincount(k.ravel(), w.ravel(), 6)[1:] / w[k > 0].sum()
    changed = 100 * w[(a != b) & (a > 0) & (b > 0)].sum() / w[a > 0].sum()
    return share(a), share(b), changed


def climate(old_file, new_file):
    import rasterio
    old, new = (rasterio.open(f).read(1) for f in (old_file, new_file))
    a, b, changed = compare_climate(old, new)
    for name, x, y in zip(("tropical", "arid", "temperate", "cold", "polar"), a, b):
        print(f"{name:9} {x:5.1f}% -> {y:5.1f}%")
    print(f"{changed:.0f}% of land moves to a different main climate")
    lat, lon = 90 - (np.arange(len(old)) + 0.5) * 180 / len(old), -180 + (np.arange(old.shape[1]) + 0.5) * 360 / old.shape[1]
    for k, when, file in ((old, "first map", "climate_old.png"), (new, "second map", "climate_new.png")):
        grid_map(file, GROUP[k], lat, lon, f"Main climate zones, {when}", "Beck et al. (2023), CC BY 4.0", classes=ZONES)


def aral(west_file, east_file, lakes):
    """Permanent water in 1984 and 2021 inside the old shoreline.

    Classes: 1 permanent, 2 new permanent, 3 lost permanent, 7 seasonal to permanent,
    8 permanent to seasonal.
    """
    import geopandas as gpd
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import from_bounds
    south, north = 42.2, 48.4
    parts = []
    for path, a, b in ((west_file, 56.6, 60), (east_file, 60, 63.6)):
        with rasterio.open(path) as d:
            w = from_bounds(a, south, b, north, d.transform).round_lengths().round_offsets()
            parts.append(d.read(1, window=w))
    t = np.hstack(parts)
    step = 0.00025
    g = gpd.read_file(lakes)
    shore = g[g.name == "Aral Sea"].geometry.buffer(0.05)
    inside = rasterize(shore, out_shape=t.shape, transform=rasterio.transform.from_origin(56.6, north, step, step), dtype="uint8")
    c = class_area(t * inside, north - (np.arange(len(t)) + 0.5) * step, step)
    start, now = c[1] + c[3] + c[8], c[1] + c[2] + c[7]
    print(f"permanent water: {start:,.0f} km2 in 1984, {now:,.0f} km2 in 2021, {100 * (1 - now / start):.0f}% gone")
    kind = np.select([np.isin(t, (1, 2, 7)), np.isin(t, (3, 8))], [1, 2], 0) * inside
    classes_grid("aral_sea.png", kind, (56.6, 63.6, south, north),
                 {1: ("permanent water in 2021", "#2b6ca3"), 2: ("permanent water lost since 1984", "#e0b07a")},
                 "The Aral Sea, 1984 and 2021", "Global Surface Water v1.4, EC JRC/Google")


if __name__ == "__main__":
    f = {"mangroves": mangroves, "climate": climate, "aral": aral}.get((sys.argv + [""])[1])
    f(*sys.argv[2:]) if f else print(__doc__)
