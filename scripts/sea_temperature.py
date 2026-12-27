"""Pacific heat, coral heat stress and Arctic sea ice from one sea temperature record.

Data:  NOAA OISST v2.1, daily, 0.25 degree, from September 1981
       https://www.ncei.noaa.gov/products/optimum-interpolation-sst
Needs: pip install numpy netCDF4 matplotlib   (and terra_map.py)

Run:   python sea_temperature.py pacific    Nino 3.4 temperature against 1991-2020, by month
       python sea_temperature.py coral      heat stress in 2023 and 2024
       python sea_temperature.py arctic     September ice area, 1982 to 2026
Each daily file is about 1.6 MB and is kept in ./data/oisst. "pacific" and "coral" read
several gigabytes, because they need about 45 years of days. "arctic" reads about 200 MB.
Every command also saves a PNG map.

Method
  pacific  mean of four days a month, average over 5 N to 5 S and 170 W to 120 W, minus the
           1991-2020 average of the same month. NOAA's own index uses every day, so its
           values can differ by a tenth of a degree or so.
  coral    after NOAA Coral Reef Watch: a HotSpot is the temperature above the warmest usual
           month. HotSpots of 1 C or more are added up over 12 weeks and given in degree
           heating weeks. At 4, bleaching is likely. At 8, corals may die.
  arctic   area with ice cover of 15% or more, mean of 8, 15 and 22 September.
"""
import datetime as dt
import os
import sys
import urllib.request

import numpy as np

from terra_map import grid_map

SOURCE = "NOAA OISST v2.1"
URL = ("https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/"
       "{0:%Y%m}/oisst-avhrr-v02r01.{0:%Y%m%d}.nc")
LAT = -89.875 + 0.25 * np.arange(720)
LON = 0.125 + 0.25 * np.arange(1440)
FOLDER = os.path.join("data", "oisst")


def day(date, name="sst"):
    """One day of the record. Rows run from south to north, columns from 0 to 360 east."""
    import netCDF4
    path = os.path.join(FOLDER, f"{date:%Y%m%d}.nc")
    if not os.path.exists(path):
        os.makedirs(FOLDER, exist_ok=True)
        body = urllib.request.urlopen(URL.format(date), timeout=120).read()
        with open(path + ".part", "wb") as f:
            f.write(body)
        os.replace(path + ".part", path)
    with netCDF4.Dataset(path) as d:
        return np.ma.filled(d[name][0, 0].astype("f4"), np.nan)


def days(dates, name="sst"):
    return np.stack([day(d, name) for d in dates])


def box_mean(field, south, north, west, east):
    """Mean over a box, weighted by true area, sea cells only."""
    r = (LAT > south) & (LAT < north)
    c = (LON > west) & (LON < east)
    part = field[np.ix_(r, c)]
    w = np.cos(np.radians(LAT[r]))[:, None] * np.isfinite(part)
    return float(np.nansum(part * w) / w.sum())


def monthly_anomaly(values, months, years, first=1991, last=2020):
    """Take away the average of the same calendar month in the base period."""
    values, months, years = map(np.asarray, (values, months, years))
    base = (years >= first) & (years <= last)
    return np.array([v - values[base & (months == m)].mean() for v, m in zip(values, months)])


def degree_heating_weeks(hotspot, step_days, window_days=84):
    """hotspot: (time, ...) degrees above the warmest usual month, values under 1 are ignored."""
    h = np.where(hotspot >= 1, hotspot, 0)
    total = np.cumsum(h, 0) * step_days / 7
    n = window_days // step_days
    out = total.copy()
    out[n:] -= total[:-n]
    return out


def ice_area(ice, limit=0.15):
    """Area in million km2 north of 40 N where ice cover is at or above the limit."""
    cell = (np.radians(0.25) * 6371.0088) ** 2 * np.cos(np.radians(LAT))[:, None]
    return float((((ice >= limit) & (LAT > 40)[:, None]) * cell).sum() / 1e6)


def pacific(end=(2026, 11)):
    ym = [(y, m) for y in range(1982, end[0] + 1) for m in range(1, 13) if (y, m) <= end]
    v = [np.mean([box_mean(day(dt.date(y, m, d)), -5, 5, 190, 240) for d in (4, 11, 18, 25)]) for y, m in ym]
    a = monthly_anomaly(v, [m for _, m in ym], [y for y, _ in ym])
    with open("nino34.csv", "w") as f:
        f.write("year,month,anomaly_c\n" + "".join(f"{y},{m},{x:.2f}\n" for (y, m), x in zip(ym, a)))
    for k in np.argsort(-a)[:6]:
        print(f"{ym[k][0]}-{ym[k][1]:02d}  {a[k]:+.1f} C")
    # map of the last month against the usual temperature of that month
    month = lambda y: np.mean([day(dt.date(y, end[1], d)) for d in (4, 11, 18, 25)], 0)
    usual = sum(month(y) for y in range(1991, 2021)) / 30
    grid_map("pacific.png", month(end[0]) - usual, LAT, LON, f"Sea temperature in {end[0]}-{end[1]:02d} against 1991-2020",
             SOURCE, "Difference in degrees C", (-3, -2, -1, -0.5, 0.5, 1, 2, 3), "RdBu_r")


def coral():
    # usual temperature of each month: the 1985-2012 mean, moved along its trend to 1988.3
    ys = np.arange(1985, 2013)
    x = ys - ys.mean()
    usual = []
    for m in range(1, 13):
        q = np.stack([np.mean([day(dt.date(y, m, d))[160:560] for d in (4, 11, 18, 25)], 0) for y in ys])
        slope = np.tensordot(x, q, (0, 0)) / (x ** 2).sum()
        usual.append(q.mean(0) + slope * (1988.2857 - ys.mean()))
    warmest = np.max(usual, 0)
    start, step = dt.date(2022, 10, 9), 2
    dates = [start + dt.timedelta(k) for k in range(0, (dt.date(2024, 12, 31) - start).days + 1, step)]
    hot = np.stack([np.nan_to_num(day(d)[160:560] - warmest) for d in dates])
    peak = degree_heating_weeks(hot, step)[84 // step:].max(0)
    np.save("coral_peak_dhw.npy", peak.astype("f4"))
    print("highest value anywhere:", round(float(peak.max()), 1), "degree heating weeks")
    print("saved coral_peak_dhw.npy: rows are latitude 49.875 S to 49.875 N, columns 0 to 360 E")
    print("To get values at reefs, read this grid at the reef outlines of Natural Earth (ne_10m_reefs).")
    grid_map("coral.png", np.where(np.isfinite(warmest), peak, np.nan), LAT[160:560], LON, "Highest coral heat stress, 2023 and 2024",
             SOURCE, "Degree heating weeks. From 4 bleaching is likely, from 8 corals may die", (1, 4, 8, 12, 16, 20), "YlOrRd")


def arctic():
    a = {}
    for y in range(1982, 2027):
        # a day without ice counts as 0, otherwise the area comes out too large
        ice = np.nan_to_num(days([dt.date(y, 9, d) for d in (8, 15, 22)], "ice")).mean(0)
        a[y] = ice_area(ice)
        if y in (1982, 2026):
            grid_map(f"arctic_{y}.png", np.where(ice >= 0.15, 100 * ice, np.nan), LAT, LON, f"Arctic sea ice, September {y}",
                     SOURCE, "Ice cover, %", (15, 30, 50, 70, 90), "Blues_r", "north")
    with open("arctic_september_ice.csv", "w") as f:
        f.write("year,million_km2\n" + "".join(f"{y},{v:.2f}\n" for y, v in a.items()))
    first = np.mean([a[y] for y in range(1982, 1992)])
    last = np.mean([a[y] for y in range(2017, 2027)])
    print(f"1982-1991 {first:.2f}, 2017-2026 {last:.2f} million km2, change {100 * (last / first - 1):+.0f}%")


if __name__ == "__main__":
    {"pacific": pacific, "coral": coral, "arctic": arctic}.get((sys.argv + [""])[1], lambda: print(__doc__))()
