"""Look at a coal mine disaster from space, and map methane in the air above India.

Data:  Copernicus Sentinel-2 (AWS open data) and Copernicus Sentinel-5P methane, as the
       cloud-ready files of the MEEO archive (AWS open data)
Method: chinakuri compares two single images, five days apart. The usual difference between
       the dates (sun, haze) is taken off first, then the change close to the mine is set
       against the change in the whole view.
       methane averages every good measurement (quality above 0.5) of the early afternoon
       passes on a grid of 0.05 degrees. Cells with fewer than 3 measurements
       and the sea stay empty.
Limits: a pixel is 10 m wide, so vehicles or a damaged building cannot be judged, and nothing
       below the ground can be seen. The methane map shows the gas in the whole column of air
       from all sources. It cannot tell a coal mine from a rice field.
Needs: pip install numpy opencv-python-headless pyproj rasterio matplotlib   (and terra_geo.py, terra_map.py)

Run:   python coal_mine.py chinakuri
       python coal_mine.py methane 2026-01-01 2026-05-30
Saves  chinakuri_before.tif and chinakuri_after.tif (red, green, blue) and chinakuri.png, or
       methane_india.tif (mean in ppb, number of measurements) and methane_india.png
"""
import concurrent.futures as cf
import datetime as dt
import re
import sys

import numpy as np

import terra_map
from terra_geo import Area, S2, get, read_warped, s2_scenes, s2_tile, save_tif
from terra_map import INK, SOFT, finish, grid_map, natural_earth, plt, rings, stretch

MINE = (86.8596, 23.6853)              # Chinakuri No. 3, as mapped by Global Energy Monitor
BEFORE, AFTER = "2026-12-09", "2026-12-14"
NEAR_KM = 0.35

S5P = "https://meeo-s5p.s3.amazonaws.com/"
WEST, SOUTH, EAST, NORTH, STEP = 66, 6, 100, 38, 0.05


# ---------------------------------------------------------------- the mine
def one_day(area, day):
    """Red, green and blue of the Sentinel-2 image of one day."""
    y, m, _ = (int(v) for v in day.split("-"))
    found = [s for s in s2_scenes(s2_tile(area.lon, area.lat), y, m) if s["date"] == day]
    if not found:
        raise SystemExit(f"no Sentinel-2 image on {day}")
    s = min(found, key=lambda s: s["empty"])
    print(day, s["path"].split("/")[-1], f"cloud {s['cloud']:.0f}% of the whole scene")
    return np.stack([read_warped(f"{S2}{s['path']}/{b}.tif", area, "cubic") for b in ("B04", "B03", "B02")])


def change(before, after, near):
    """Mean change close to the mine and in the whole view, in reflectance x 10000."""
    d = after.astype("f4") - before.astype("f4")
    d -= np.median(d, axis=(1, 2), keepdims=True)
    d = np.abs(d).mean(0)
    return float(d[near].mean()), float(d.mean())


def chinakuri():
    area = Area(*MINE, 7, 1400)
    v = (np.arange(area.nx) + 0.5) * area.px - area.w / 2
    near = np.hypot(*np.meshgrid(v, v)) < NEAR_KM
    a, b = one_day(area, BEFORE), one_day(area, AFTER)
    close, whole = change(a, b, near)
    print(f"mean change within {NEAR_KM * 1000:.0f} m of the mine {close:.0f}, in the whole view {whole:.0f} (reflectance x 10000)")
    print("the ground near the mine changed", "less" if close < whole else "more", "than the view as a whole")
    save_tif("chinakuri_before.tif", a, area)
    save_tif("chinakuri_after.tif", b, area)

    # give both images the same colour balance, so that only real change stands out
    b = b * (np.median(a, axis=(1, 2), keepdims=True) / np.median(b, axis=(1, 2), keepdims=True))
    both = stretch(np.concatenate([a, b], 2))
    fig = plt.figure(figsize=(12, 7.4), facecolor="white")
    fig.text(0.03, 0.95, "Chinakuri No. 3 coal mine, before and after the explosion", fontsize=17, weight="bold", color=INK, va="center")
    fig.text(0.03, 0.905, "Kulti, near Asansol, West Bengal, India. The explosion was on 13 December 2026, more than 300 m below the ground.",
             fontsize=10.5, color=SOFT, va="center")
    half = area.w / 2
    for k, (day, word) in enumerate(((BEFORE, "before"), (AFTER, "after"))):
        ax = fig.add_axes([0.03 + 0.475 * k, 0.095, 0.465, 0.755])
        ax.imshow(both[:, k * area.nx:(k + 1) * area.nx], extent=(-half, half, -half, half))
        ax.add_patch(plt.Circle((0, 0), NEAR_KM, fill=False, color="white", lw=2))
        ax.text(0, NEAR_KM + 0.12, "mapped mine position", color="white", fontsize=9.5, weight="bold", ha="center",
                bbox=dict(color="#1b2a2f", alpha=0.6, lw=0, pad=2.5))
        d = dt.date.fromisoformat(day)
        ax.text(-half + 0.15, half - 0.15, f"{d.day} {d:%B %Y}, {word}", color="white", fontsize=12, weight="bold", va="top",
                bbox=dict(color="#1b2a2f", alpha=0.75, lw=0, pad=5))
        ax.plot([half - 1.25, half - 0.25], [-half + 0.25] * 2, color="white", lw=4, solid_capstyle="butt")
        ax.text(half - 0.75, -half + 0.33, "1 km", color="white", fontsize=10, weight="bold", ha="center")
        ax.axis("off")
    fig.text(0.03, 0.035, "Data: Copernicus Sentinel-2. North is up. Map: Terra Geospatial research scripts, terrageospatial.in/blog", fontsize=8.5, color=SOFT)
    finish(fig, "chinakuri.png")


# ---------------------------------------------------------------- methane
def passes(day):
    """The methane files of one day whose orbit crosses India, at about 13:30 local time."""
    t = get(f"{S5P}?list-type=2&prefix=COGT/OFFL/L2__CH4___/{day:%Y/%m/%d}/").decode()
    keys = re.findall(r"<Key>([^<]*PRODUCT_methane_mixing_ratio_4326\.tif)<", t)
    return [k for k in keys if "050000" <= re.search(r"_\d{8}T(\d{6})_", k)[1] <= "101500"]


def read_pass(key):
    """Methane in ppb and quality from 0 to 1, on the map grid."""
    import rasterio
    from pyproj import CRS
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    out = []
    for k in (key, key.replace("methane_mixing_ratio", "qa_value")):
        with rasterio.open("/vsicurl/" + S5P + k) as d, WarpedVRT(
                d, crs=CRS.from_epsg(4326), transform=from_origin(WEST, NORTH, STEP, STEP), width=round((EAST - WEST) / STEP),
                height=round((NORTH - SOUTH) / STEP), resampling=Resampling.nearest, nodata=0) as v:
            out.append(v.read(1).astype("f4"))
    quality = out[1] / 100 if np.nanmax(out[1]) > 1.5 else out[1]
    return out[0], quality


def on_land(lon, lat):
    """True where the middle of a grid cell lies on land. The sea has few measurements, in stripes."""
    from matplotlib.path import Path
    x, y = np.meshgrid(lon, lat)
    out = np.zeros(x.shape, bool)
    for f in natural_earth("ne_50m_land"):
        for p in rings(f):
            if p[:, 0].max() > lon.min() and p[:, 0].min() < lon.max() and p[:, 1].max() > lat.min() and p[:, 1].min() < lat.max():
                out |= Path(p).contains_points(np.column_stack([x.ravel(), y.ravel()])).reshape(x.shape)
    return out


def draw(mean, lon, lat, first, last):
    mean = np.where(on_land(lon, lat), mean, np.nan)
    print("middle 90% of the land: {:.0f} to {:.0f} ppb, middle value {:.0f}".format(*np.nanpercentile(mean, (5, 95, 50))))
    near = (np.abs(lat[:, None] - MINE[1]) < 0.5) & (np.abs(lon[None] - MINE[0]) < 0.5)
    print(f"one degree square around Chinakuri: {np.nanmean(mean[near]):.0f} ppb")
    terra_map.LAND = "ne_50m_land"
    word = lambda d: f"{d.day} {d:%B %Y}"
    grid_map("methane_india.png", mean, lat, lon, "Methane in the air above India", "Copernicus Sentinel-5P, land only",
             f"mean methane in the air column, ppb, {word(first)} to {word(last)}, all sources (white: too few good measurements)",
             [1890, 1900, 1910, 1920, 1930, 1940, 1950, 1960], "inferno", (66, 6, 98, 37), points=[("Chinakuri", *MINE)])


def methane(first, last):
    first, last = dt.date.fromisoformat(first), dt.date.fromisoformat(last)
    days = [first + dt.timedelta(i) for i in range((last - first).days + 1)]
    with cf.ThreadPoolExecutor(12) as ex:
        keys = [k for part in ex.map(passes, days) for k in part]
    print(len(days), "days,", len(keys), "satellite passes")
    shape = round((NORTH - SOUTH) / STEP), round((EAST - WEST) / STEP)
    total, count, failed = np.zeros(shape), np.zeros(shape), 0

    def safe(k):
        try:
            return read_pass(k)
        except Exception:
            return None

    with cf.ThreadPoolExecutor(12) as ex:
        for i, got in enumerate(ex.map(safe, keys), 1):
            if got is None:
                failed += 1
                continue
            ppb, quality = got
            good = (ppb > 1600) & (ppb < 2200) & (quality > 0.5) & (quality <= 1)
            total[good] += ppb[good]
            count[good] += 1
            if i % 50 == 0:
                print(" ", i, "read", flush=True)
    if failed:
        print(failed, "passes could not be read and are left out")
    mean = np.where(count >= 3, total / np.maximum(count, 1), np.nan)
    lon, lat = WEST + (np.arange(shape[1]) + 0.5) * STEP, NORTH - (np.arange(shape[0]) + 0.5) * STEP

    import rasterio
    from rasterio.transform import from_origin
    from pyproj import CRS
    with rasterio.open("methane_india.tif", "w", driver="GTiff", width=shape[1], height=shape[0], count=2, dtype="float32",
                       crs=CRS.from_epsg(4326), transform=from_origin(WEST, NORTH, STEP, STEP), compress="deflate") as d:
        d.write(np.stack([np.nan_to_num(mean), count]).astype("f4"))
    print("saved methane_india.tif")
    draw(mean, lon, lat, first, last)


if __name__ == "__main__":
    if sys.argv[1:] == ["chinakuri"]:
        chinakuri()
    elif len(sys.argv) == 4 and sys.argv[1] == "methane":
        methane(*sys.argv[2:])
    else:
        print(__doc__)
