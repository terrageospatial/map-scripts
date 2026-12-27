"""Make a cloud-free Sentinel-2 image and a matching height model for one place.

Data:  Copernicus Sentinel-2 L2A (AWS open data), Terrain Tiles heights (Mapzen, AWS)
Method: take the clearest scenes of the chosen months, remove cloud and shadow with the
       scene classification layer, then take the middle value (or a chosen percentile)
       of what is left for each pixel.
Needs: pip install numpy opencv-python-headless pyproj rasterio matplotlib   (and terra_geo.py, terra_map.py)

Run:   python satellite_relief.py gangotri
Saves  <name>_image.tif (red, green, blue reflectance x 10000) and <name>_height.tif (metres).
       Load both in QGIS and use the height file for a 3D view or a hillshade.
       Also saves both as PNG maps, the heights with a hillshade.
"""
import sys

import numpy as np

from terra_geo import Area, elevation, save_tif, sentinel2
from terra_map import area_map, image_map, nice

span = lambda ys, ms: [(y, m) for y in ys for m in ms]

# lon, lat, size in km, months, percentile (lower hides thin cloud and fresh snow), highest cloud %
PLACES = {
    "gangotri": (79.10, 30.86, 44, span((2024, 2025), (9, 10)), 0.35, 30),
    "everest": (86.88, 27.96, 40, span((2023, 2024, 2025), (10, 11)), 0.35, 30),
    "westernghats": (77.06, 10.15, 46, span((2024, 2025, 2026), (1, 2, 12)), 0.5, 30),
    "kilimanjaro": (37.355, -3.07, 46, span((2023, 2024, 2025), (1, 2, 8, 9, 10)), 0.35, 30),
    "aletsch": (8.05, 46.47, 34, span((2023, 2024, 2025), (8, 9)), 0.35, 30),
    "moreno": (-73.13, -50.50, 40, span((2023, 2024, 2025, 2026), (1, 2, 3, 12)), 0.35, 30),
    "terraces": (121.10, 16.92, 16, span((2023, 2024, 2025, 2026), (2, 3, 4, 5)), 0.5, 60),
    "ngorongoro": (35.56, -3.18, 42, span((2022, 2023, 2024, 2025), (5, 6, 7, 8, 9)), 0.5, 50),
    "grandcanyon": (-112.10, 36.13, 40, span((2024, 2025, 2026), (5, 6, 7)), 0.6, 30),
    "maunaloa": (-155.55, 19.55, 120, span((2023, 2024, 2025), (1, 2, 6, 7, 8, 9)), 0.5, 45),
    "bhutan": (89.55, 27.50, 44, span((2023, 2024, 2025), (10, 11, 12)), 0.5, 30),
    "ladakh": (77.60, 34.17, 46, span((2024, 2025), (8, 9)), 0.5, 30),
    "atacama": (-68.30, -23.45, 80, span((2025, 2026), (3, 4, 5, 6)), 0.5, 30),
    "bingham": (-112.15, 40.52, 16, span((2024, 2025), (6, 7, 8, 9)), 0.5, 30),
}


def main(name):
    lon, lat, km, months, q, cloud = PLACES[name]
    area = Area(lon, lat, km)
    z = elevation(area)
    img, dates = sentinel2(area, months, q=q, max_cloud=cloud)
    print(f"{name}: {km} x {km} km, heights {z.min():,.0f} to {z.max():,.0f} m, images {dates[0]} to {dates[-1]}")
    rgb = np.stack([img[b] for b in ("B04", "B03", "B02")])
    save_tif(name + "_image.tif", rgb, area)
    save_tif(name + "_height.tif", z.astype("f4"), area)
    image_map(name + "_image.png", rgb, area, f"{nice(name)} from space", "Copernicus Sentinel-2")
    step = next(s for s in (10, 20, 50, 100, 200, 250, 500, 1000, 2000) if (z.max() - z.min()) / s <= 9)
    levels = np.arange(np.ceil(z.min() / step), np.floor(z.max() / step) + 1) * step
    area_map(name + "_height.png", z, area, f"Heights: {nice(name)}", "Terrain Tiles (Mapzen)",
             label="Height in metres", cmap="gist_earth", levels=levels)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in PLACES:
        main(sys.argv[1])
    else:
        print(__doc__)
        print("Places:", ", ".join(PLACES))
