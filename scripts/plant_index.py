"""Greenness and burned land from Sentinel-2, and the yearly cycle of green from VIIRS.

Data:  Copernicus Sentinel-2 L2A, AWS open data
       NOAA Climate Data Record of NDVI, VIIRS, daily, 0.05 degree
         https://www.ncei.noaa.gov/products/climate-data-records/normalized-difference-vegetation-index
Needs: pip install numpy scipy opencv-python-headless pyproj rasterio netCDF4 geopandas
       matplotlib (and terra_geo.py, terra_map.py)

Run:   python plant_index.py city 77.209 28.614 2026 10     Delhi, October 2026
       python plant_index.py nile
       python plant_index.py fire
       python plant_index.py year folder_with_viirs_nc_files ne_50m_land.zip

Method
  city   NDVI = (near infrared - red) / (near infrared + red) above 0.4, in a 10.8 km
         square, water left out. Our article used one clear day for each city; this script takes
         the clearest scenes of the month, so its figure can differ by a few points.
  nile   the same index above 0.3, June 2026.
  fire   the burn ratio (near infrared - short-wave infrared) / (sum) before and after.
         A drop of more than 0.27 counts as burned.
  year   the greenest of the clear passes in each month, then the share of northern land
         where NDVI is above 0.5.
Every command also saves a map as PNG ("year" saves January and August).
"""
import glob
import os
import sys

import numpy as np

from terra_geo import Area, save_tif, sentinel2
from terra_map import area_map, grid_map


def ratio(a, b):
    a, b = a.astype("f4"), b.astype("f4")
    return (a - b) / (a + b + 1)


def green_share(red, green, nir, limit):
    """Percent of land with an NDVI above the limit. Open water is not land."""
    water = ratio(green, nir) > 0
    plants = (ratio(nir, red) > limit) & ~water
    return 100 * plants.sum() / max((~water).sum(), 1), plants


def burned(before, after, limit=0.27):
    """True where the burn ratio fell by more than the limit and plants stood before."""
    from scipy.ndimage import binary_opening, gaussian_filter
    a, b = ratio(*before), ratio(*after)
    drop = gaussian_filter(a - b, 0.6)
    return binary_opening((drop > limit) & (a > 0.05))


def city(lon, lat, year, month, name="city", km=10.8, limit=0.4):
    area = Area(float(lon), float(lat), km, 1080)
    img, days = sentinel2(area, [(int(year), int(month))], ("B04", "B03", "B08"), keep=1)
    share, plants = green_share(img["B04"], img["B03"], img["B08"], limit)
    print(f"{share:.0f}% green, image from {', '.join(days)}")
    save_tif(name + "_green.tif", plants.astype("u1"), area)
    kind = np.where(plants, 1, np.where(ratio(img["B03"], img["B08"]) > 0, 2, 0))
    area_map(name + "_green.png", kind, area, f"{name.capitalize()}: {share:.0f}% of the land is green", "Copernicus Sentinel-2",
             {1: ("green", "#2e8b57"), 2: ("water", "#8fb8d0")}, base=img["B04"])


def nile():
    # a smaller view than in our article, so the figure will not be exactly the same
    city(30.95, 30.75, 2026, 6, "nile", 40, 0.3)


def fire():
    # square around the fire near Piodao, central Portugal
    area = Area(-7.72, 40.17, 60, 1334)
    before, d0 = sentinel2(area, [(2025, 7), (2025, 8)], ("B8A", "B12"), keep=2, max_cloud=10)
    after, d1 = sentinel2(area, [(2025, 9)], ("B8A", "B12"), keep=2, max_cloud=20)
    if max(d0) >= "2025-08-13":
        raise SystemExit("a 'before' image is from after the fire began: use July only")
    m = burned((before["B8A"], before["B12"]), (after["B8A"], after["B12"]))
    print(f"about {area.km2(m):,.0f} km2 burned, {d0} against {d1}")
    save_tif("fire_burned.tif", m.astype("u1"), area)
    area_map("fire_burned.png", m.astype("u1"), area, "Land burned in August 2025, central Portugal",
             "Copernicus Sentinel-2", {1: ("burned", "#c2410c")}, base=after["B8A"])


def year(folder, land_file):
    import geopandas as gpd
    import netCDF4
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    land = rasterize([(g, 1) for g in gpd.read_file(land_file).geometry], out_shape=(1800, 3600),
                     transform=from_origin(-180, 90, 0.1, 0.1), dtype="uint8") > 0
    lat = 90 - (np.arange(1800) + 0.5) * 0.1
    w = np.cos(np.radians(lat))[:, None] * land * (lat > 0)[:, None]
    for month in range(1, 13):
        best = np.full((1800, 3600), -32000, "i2")
        for path in sorted(glob.glob(os.path.join(folder, f"*_2024{month:02d}??_*.nc"))):
            with netCDF4.Dataset(path) as d:
                d.set_auto_maskandscale(False)
                v = d["NDVI"][0]
            v = np.where(v < -1000, -32000, v).reshape(1800, 2, 3600, 2).max((1, 3))
            best = np.maximum(best, v)
        print(f"2024-{month:02d}  {100 * ((best > 5000) * w).sum() / w.sum():.0f}% of northern land is densely green")
        if month in (1, 8):
            grid_map(f"green_2024-{month:02d}.png", np.where(land & (best > -32000), best / 1e4, np.nan), lat,
                     -180 + (np.arange(3600) + 0.5) * 0.1, f"Plant greenness, {'January' if month == 1 else 'August'} 2024",
                     "NOAA Climate Data Record of NDVI, VIIRS", "NDVI", (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8), "YlGn")


if __name__ == "__main__":
    f = {"city": city, "nile": nile, "fire": fire, "year": year}.get((sys.argv + [""])[1])
    f(*sys.argv[2:]) if f else print(__doc__)
