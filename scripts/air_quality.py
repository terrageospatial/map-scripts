"""How many people breathe fine particles (PM2.5) above the WHO limits?

Data:  SatPM2.5 V6.GL.03, yearly maps, Washington University in St. Louis, CC BY 4.0
         https://sites.wustl.edu/acag/datasets/surface-pm2-5/
       NOAA GEFS-Aerosols forecast, https://registry.opendata.aws/noaa-gefs/
       Kontur Population (2023), CC BY 4.0, https://data.humdata.org/organization/kontur
Needs: pip install numpy netCDF4 geopandas pyogrio rasterio pyproj matplotlib   (and terra_map.py)

Run once:  python air_quality.py people kontur_population_20231101.gpkg   makes people.npz
Then:      python air_quality.py world  folder_with_yearly_nc_files       1998 to 2024
           python air_quality.py china  folder_with_yearly_nc_files  ne_50m_admin_0_countries.zip
           python air_quality.py now    folder_with_gefs_grib_files       one file per time step

Download the input files yourself from the pages above. For "now" we used the 0.25 degree
PM2.5 field of 16 to 21 December 2026, every three hours. The files hold several PMTF records:
take the one marked "aerosol=Total aerosol" in the .idx list, not dust or sea salt alone.
"world", "china" and "now" also save a PNG map: the last year, or the mean of all time steps.
Limits: "world" and "china" use where people lived in 2023 for every year, so the change
shown is a change in the air, not in the population. All maps are estimates, not readings.
"""
import glob
import os
import re
import sys

import numpy as np

from terra_map import grid_map

BANDS = (5, 10, 15, 25, 35)          # ug/m3 a year. 5 is the WHO guideline (2021)
DAILY_LIMIT = 15                     # ug/m3 over 24 hours, WHO guideline (2021)


def people(path):
    """Centre point and population of every Kontur hexagon."""
    import geopandas as gpd
    g = gpd.read_file(path, columns=["population"])
    c = g.geometry.centroid.to_crs(4326)
    np.savez("people.npz", lon=c.x.values.astype("f4"), lat=c.y.values.astype("f4"), n=g["population"].values)
    print(f"{len(g):,} hexagons, {g['population'].sum() / 1e9:.2f} billion people")


def at_points(grid, lat0, dlat, lon0, dlon, lat, lon):
    """Value of the nearest cell for each point, nan outside the grid."""
    r = np.round((lat - lat0) / dlat).astype(int)
    c = np.round((lon - lon0) / dlon).astype(int)
    ok = (r >= 0) & (r < grid.shape[0]) & (c >= 0) & (c < grid.shape[1])
    out = np.full(len(lat), np.nan, "f4")
    out[ok] = grid[r[ok], c[ok]]
    return out


def shares(value, n, bands=BANDS):
    """Percent of people in each band, from cleanest to dirtiest."""
    ok = np.isfinite(value)
    k = np.searchsorted(bands, value[ok])            # 5.0 itself still counts as within 5
    return 100 * np.bincount(k, n[ok], len(bands) + 1) / n[ok].sum()


def average(value, n):
    ok = np.isfinite(value)
    return float((value[ok] * n[ok]).sum() / n[ok].sum())


def yearly(folder):
    import netCDF4
    for path in sorted(glob.glob(os.path.join(folder, "*.nc"))):
        year = int(re.search(r"(19|20)\d{2}(?=\d{2}[-.])", os.path.basename(path)).group())
        with netCDF4.Dataset(path) as d:
            la, lo = np.array(d["lat"][:]), np.array(d["lon"][:])
            yield year, np.ma.filled(d["PM25"][:], np.nan), la[0], la[1] - la[0], lo[0], lo[1] - lo[0]


def pm_map(path, z, lat0, dlat, lon0, dlon, title, source, view="world"):
    grid_map(path, z, lat0 + np.arange(z.shape[0]) * dlat, lon0 + np.arange(z.shape[1]) * dlon, title, source,
             "PM2.5 in ug/m3", BANDS, "YlOrRd", view)


def world(folder):
    z = np.load("people.npz")
    print("year  mean  above 5  above 35 ug/m3")
    for year, *grid in yearly(folder):
        v = at_points(*grid, z["lat"], z["lon"])
        s = shares(v, z["n"].astype("f8"))
        print(f"{year}  {average(v, z['n'].astype('f8')):4.1f}  {100 - s[0]:6.1f}%  {s[-1]:6.1f}%")
    pm_map("air_world.png", *grid, f"Fine particles in the air, {year}", "SatPM2.5 V6.GL.03, WUSTL (CC BY 4.0)")


def china(folder, borders):
    import geopandas as gpd
    z = np.load("people.npz")
    g = gpd.read_file(borders)
    shape = g[g.ADM0_A3 == "CHN"].union_all()
    points = gpd.GeoSeries(gpd.points_from_xy(z["lon"], z["lat"]), crs=4326)
    inside = points.sindex.query(shape, predicate="contains")
    for year, *grid in yearly(folder):
        v = at_points(*grid, z["lat"][inside], z["lon"][inside])
        print(year, f"{average(v, z['n'][inside].astype('f8')):.1f} ug/m3")
    pm_map("air_china.png", *grid, f"Fine particles in the air, {year}", "SatPM2.5 V6.GL.03, WUSTL (CC BY 4.0)", (73, 18, 135, 54))


def now(folder):
    import rasterio
    z = np.load("people.npz")
    n = z["n"].astype("f8")
    out, total = [], 0
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        with rasterio.open(path) as d:
            q, west = d.read(1), d.bounds.left
        if q.max() < 1:
            q = q * 1e9                              # kg to micrograms
        total = total + q
        lon0 = round(west / 0.25) * 0.25
        east = (z["lon"] - lon0) % 360
        east[east >= 359.875] = 0                    # the grid wraps around
        v = at_points(q, 90, -0.25, 0, 0.25, z["lat"], east)
        out.append(100 * n[v > DAILY_LIMIT].sum() / n.sum())
        print(os.path.basename(path), f"{out[-1]:.1f}%")
    print(f"average share of people above {DAILY_LIMIT} ug/m3: {np.mean(out):.0f}%")
    pm_map("air_now.png", total / len(out), 90, -0.25, lon0, 0.25, "Fine particles in the air, mean of the period", "NOAA GEFS-Aerosols")


if __name__ == "__main__":
    f = {"people": people, "world": world, "china": china, "now": now}.get((sys.argv + [""])[1])
    f(*sys.argv[2:]) if f and len(sys.argv) > 2 else print(__doc__)
