"""World warming and monsoon figures from the ERA5 reanalysis.

Data:  ERA5 (Copernicus/ECMWF), as prepared for WeatherBench 2 on Google public storage
Needs: pip install numpy xarray zarr gcsfs matplotlib   (and terra_map.py)

Run:   python era5_climate.py warming     yearly temperature 1959 to 2022, land, ocean, Arctic
       python era5_climate.py rain        average rain through the year, 1990 to 2019
The first run reads a lot of data over the network and can take a long time.
Saves  warming.csv, era5_year.npy and warming.png, or rain.npy, rain_january.png and rain_july.png
"""
import os
import sys

import numpy as np

from terra_map import grid_map

SOURCE = "ERA5, Copernicus/ECMWF, through WeatherBench 2"
BUCKET = "gs://weatherbench2/datasets/"
DAILY = BUCKET + "era5_daily/1959-2023_01_10-1h-240x121_equiangular_with_poles_conservative.zarr"
CLIMATE = BUCKET + "era5-hourly-climatology/1990-2019_6h_1440x721.zarr"


def open_zarr(path):
    import xarray as xr
    return xr.open_zarr(path, storage_options=dict(token="anon"))


def mean(field, lat, where=None):
    """Average weighted by true area. field ends in (lat, lon)."""
    w = np.cos(np.radians(lat)).clip(0)[:, None] * np.ones(field.shape[-1])
    if where is not None:
        w = w * where
    return (field * w).sum((-2, -1)) / w.sum()


def warming():
    lat = np.linspace(-90, 90, 121)
    if not os.path.exists("era5_year.npy"):
        d = open_zarr(DAILY)["2m_temperature"]
        y = d.time.dt.year.values
        np.save("era5_year.npy", np.stack([
            d.isel(time=np.where(y == k)[0]).mean("time").transpose("latitude", "longitude").values
            for k in range(1959, 2023)]).astype("f4"))
    t = np.load("era5_year.npy")
    base = t[:30].mean(0)                       # 1959 to 1988
    g = mean(t - base, lat)
    change = t[-10:].mean(0) - base             # 2013 to 2022
    print(f"world: last ten years {g[-10:].mean():+.2f} C against 1959 to 1988")
    print(f"Arctic, north of 66.5 N: {mean(change, lat, (lat > 66.5)[:, None]):+.2f} C")
    if os.path.exists("land_1p5.npy"):          # optional 121 x 240 mask, 1 = land, same grid
        land = np.load("land_1p5.npy") > 0
        print(f"land {mean(change, lat, land):+.2f} C, ocean {mean(change, lat, ~land):+.2f} C")
    with open("warming.csv", "w") as f:
        f.write("year,anomaly_c\n" + "".join(f"{1959 + i},{v:.3f}\n" for i, v in enumerate(g)))
    grid_map("warming.png", change, lat, np.arange(240) * 1.5, "Warming: 2013-2022 against 1959-1988", SOURCE,
             "Change in degrees C", (-4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4), "RdBu_r")


def rain():
    d = open_zarr(CLIMATE)["total_precipitation_24hr"].isel(hour=0)
    p = d.values * 1000                         # metres to mm a day, one map per day of the year
    np.save("rain.npy", np.stack([p[a:a + 30].mean(0) for a in range(0, 360, 10)]).astype("f4"))
    lat, lon = d.latitude.values, d.longitude.values
    for name, y, x in (("Mumbai", 19.08, 72.88), ("Delhi", 28.6, 77.2), ("Kochi", 9.93, 76.27), ("Kolkata", 22.57, 88.36)):
        s = p[:, abs(lat - y).argmin(), abs(lon - x).argmin()]
        print(f"{name}: {s.sum():,.0f} mm a year, June to September {100 * s[152:274].sum() / s.sum():.0f}%, "
              f"January {s[:31].sum():.0f} mm, July {s[182:213].sum():.0f} mm")
    for name, a, b in (("January", 0, 31), ("July", 182, 213)):
        grid_map(f"rain_{name.lower()}.png", p[a:b].mean(0), lat, lon, f"Average rain in {name}, 1990 to 2019", SOURCE,
                 "Millimetres a day", (1, 2, 4, 6, 10, 15, 20), "GnBu")


if __name__ == "__main__":
    {"warming": warming, "rain": rain}.get((sys.argv + [""])[1], lambda: print(__doc__))()
