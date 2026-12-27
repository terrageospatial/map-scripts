"""Ozone hole, sunlight and wind from the NOAA weather model.

Data:  NOAA Global Forecast System (GFS), 0.25 degree, public archive on AWS
       https://registry.opendata.aws/noaa-gfs-bdp-pds/
Needs: pip install numpy rasterio matplotlib   (and terra_map.py)

Run:   python weather_model.py ozone 2026-08-01 2026-12-15
       python weather_model.py sunlight 2026-06-20
       python weather_model.py wind 2026-12-17 2026-12-21
Only the one field that is needed is read from each file, not the whole forecast.
Saves  ozone.png (the last day), sunlight.png (mean of the day) or wind.png (mean of the days)

Method
  ozone     area south of 40 S with less than 220 Dobson units, from the 3-hour forecast
            of each day. This is a model, not a measurement.
  sunlight  downward short-wave radiation at the ground, hour by hour, times the area of
            the Earth, against the energy the world used in 2024.
  wind      share of the planet's surface with wind of 4 m/s or more, 10 m above ground.
"""
import datetime as dt
import sys
import urllib.request

import numpy as np

from terra_map import grid_map

SOURCE = "NOAA Global Forecast System"
BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/"
EARTH_M2 = 5.1006e14
WORLD_ENERGY_TWH = 176_737         # 2024, Energy Institute through Our World in Data
LAT = 90 - 0.25 * np.arange(721)
LON = 0.25 * np.arange(1440)
WEIGHT = np.cos(np.radians(LAT)).clip(0)


def pick(index, field, level, what=""):
    """Byte range of one field in a GRIB file, from its .idx text."""
    rows = [r.split(":") for r in index.strip().splitlines()]
    for i, r in enumerate(rows):
        if r[3] == field and r[4] == level and what in r[5]:
            end = int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else ""
            return int(r[1]), end
    raise KeyError(f"{field} at {level} is not in this file")


def field(day, run, hour, name, level, what=""):
    """One global field, rows from 90 N to 90 S, columns from 0 to 360 E."""
    from rasterio.io import MemoryFile
    url = f"{BUCKET}gfs.{day:%Y%m%d}/{run:02d}/atmos/gfs.t{run:02d}z.pgrb2.0p25.f{hour:03d}"
    index = urllib.request.urlopen(url + ".idx", timeout=60).read().decode()
    a, b = pick(index, name, level, what)
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    with MemoryFile(urllib.request.urlopen(req, timeout=120).read()) as m, m.open() as d:
        # some versions of GDAL start the grid at 180 W, so turn it to start at 0
        return np.roll(d.read(1).astype("f4"), round((d.bounds.left + 0.125) / 0.25), 1)


def hole_area(ozone, limit=220):
    """Million km2 south of 40 S under the limit."""
    cell = (np.radians(0.25) * 6371.007) ** 2 * WEIGHT
    return float((((ozone < limit) & (LAT < -40)[:, None]) * cell[:, None]).sum() / 1e6)


def world_mean(f):
    return float((f.mean(1) * WEIGHT).sum() / WEIGHT.sum())


def unmix(averages):
    """The model gives the mean since the start of a 6-hour block. Turn that into single hours."""
    out, before = [], 0
    for h, a in enumerate(averages, 1):
        out.append(np.clip(a * h - before, 0, None))
        before = a * h
    return out


def dates(first, last):
    a, b = dt.date.fromisoformat(first), dt.date.fromisoformat(last)
    return [a + dt.timedelta(k) for k in range((b - a).days + 1)]


def ozone(first, last):
    for d in dates(first, last):
        o = field(d, 0, 3, "TOZNE", "entire atmosphere (considered as a single layer)")
        print(d, f"{hole_area(o):5.1f} million km2, lowest {o[LAT < -40].min():.0f} Dobson units", flush=True)
    grid_map("ozone.png", o, LAT, LON, f"Ozone over the south, {d}", SOURCE, "Dobson units. The ozone hole is below 220",
             (160, 190, 220, 250, 280, 310, 340, 370), "RdYlBu", "south")


def sunlight(day):
    d = dt.date.fromisoformat(day)
    hours, total = [], 0
    for run in (0, 6, 12, 18):
        block = [field(d, run, h, "DSWRF", "surface", "ave") for h in range(1, 7)]
        single = unmix(block)
        hours += [world_mean(x) for x in single]
        total = total + sum(single)
    twh = np.array(hours) * EARTH_M2 / 1e12          # W/m2 for one hour, over the whole Earth
    print(f"average {np.mean(hours):.0f} W/m2 at the ground")
    print(f"one day: {twh.sum() / 1e6:.2f} million TWh = {twh.sum() / WORLD_ENERGY_TWH:.1f} years of world energy use")
    print(f"one year of energy use arrives in {WORLD_ENERGY_TWH / twh.mean():.1f} hours")
    grid_map("sunlight.png", total / 24, LAT, LON, f"Sunlight at the ground, {day}", SOURCE, "Mean of the day in W/m2",
             (50, 100, 150, 200, 250, 300, 350), "inferno")


def wind(first, last):
    out, total = [], 0
    for d in dates(first, last):
        for run in (0, 6, 12, 18):
            u, v = (field(d, run, 0, k, "10 m above ground") for k in ("UGRD", "VGRD"))
            speed = np.hypot(u, v)
            total = total + speed
            out.append(100 * world_mean((speed >= 4).astype("f4")))
            print(d, f"{run:02d} UTC  {out[-1]:.1f}%", flush=True)
    print(f"average share of the planet at 4 m/s or more: {np.mean(out):.0f}%")
    grid_map("wind.png", total / len(out), LAT, LON, "Mean wind speed, " + (first if first == last else f"{first} to {last}"), SOURCE, "m/s, 10 m above ground",
             (2, 4, 6, 8, 10, 12), "viridis")


if __name__ == "__main__":
    f = {"ozone": ozone, "sunlight": sunlight, "wind": wind}.get((sys.argv + [""])[1])
    f(*sys.argv[2:]) if f and len(sys.argv) > 2 else print(__doc__)
