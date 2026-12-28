"""Rain of two storms, one after the other, from the NOAA radar and gauge record.

Data:  NOAA Multi-Radar Multi-Sensor (MRMS), rain and melted snow, 0.01 degree, public archive on AWS
       https://registry.opendata.aws/noaa-mrms-pds/
Needs: pip install numpy opencv-python-headless matplotlib   (and terra_map.py)

Run:   python winter_storms.py 2026-12-25T12 72 2026-12-28T22 24
       The numbers are the end of the first storm (UTC), its length in hours, and the same
       for the second storm. MRMS offers lengths of 1, 3, 6, 12, 24, 48 and 72 hours.
Saves  winter_storms.png, a map of the land where both storms brought a lot of rain

Method
  Each file gives the total for the hours before its time stamp, from radar corrected with
  rain gauges. We average it to cells of 0.05 degree (about 5 km) and mark the cells with at
  least 50 mm from the first storm and at least 20 mm from the second. Both limits are our
  own choice. Areas count land of the United States only and use the true size of each cell.
"""
import gzip
import struct
import sys
import urllib.request

import cv2
import numpy as np

import terra_map
from terra_map import grid_map, natural_earth, rings

BUCKET = "https://noaa-mrms-pds.s3.amazonaws.com/CONUS/"
FIRST_MM, SECOND_MM = 50, 20
VIEW = (-85, 32, -66.5, 47.6)              # west, south, east, north
STEP = 5                                   # MRMS cells in one map cell
CITIES = [("New York", -74.0, 40.7), ("Boston", -71.06, 42.36), ("Washington", -77.04, 38.9), ("Wilmington", -77.94, 34.22)]


def signed(b):
    """GRIB keeps the sign in the first bit."""
    n = int.from_bytes(b, "big")
    top = 1 << (8 * len(b) - 1)
    return -(n - top) if n & top else n


def decode(raw):
    """One MRMS field (GRIB edition 2, picture packed as PNG): values, latitudes, longitudes."""
    at, grid = 16, {}
    while raw[at:at + 4] != b"7777":
        size, number = struct.unpack(">IB", raw[at:at + 5])
        s = raw[at:at + size]
        if number == 3:
            nx, ny = struct.unpack(">II", s[30:38])
            north, west = signed(s[46:50]) / 1e6, signed(s[50:54]) / 1e6
            dx, dy = (v / 1e6 for v in struct.unpack(">II", s[63:71]))
            if s[71] != 0:
                raise ValueError("this file does not start in the north-west")
        elif number == 5:
            if struct.unpack(">H", s[9:11])[0] != 41:
                raise ValueError("this file is not packed as PNG")
            ref, two, ten = struct.unpack(">f", s[11:15])[0], signed(s[15:17]), signed(s[17:19])
        elif number == 7:
            picture = cv2.imdecode(np.frombuffer(s[5:], "u1"), cv2.IMREAD_UNCHANGED).astype("f8")
        at += size
    z = (ref + picture.reshape(ny, nx) * 2.0 ** two) / 10.0 ** ten
    lon = (west + dx * np.arange(nx) + 180) % 360 - 180
    return np.where(z < 0, np.nan, z), north - dy * np.arange(ny), lon      # below 0 means no data


def rain(end, hours):
    """Millimetres in the hours before the end, for the view, on the finest grid."""
    stamp = end.replace("-", "").replace("T", "-") + "0000"
    name = f"MultiSensor_QPE_{int(hours):02d}H_Pass2_00.00"
    url = f"{BUCKET}{name}/{stamp[:8]}/MRMS_{name}_{stamp}.grib2.gz"
    print("reading", url.rsplit("/", 1)[1], flush=True)
    z, lat, lon = decode(gzip.decompress(urllib.request.urlopen(url, timeout=120).read()))
    a, b = (lat > VIEW[1]) & (lat < VIEW[3]), (lon > VIEW[0]) & (lon < VIEW[2])
    return z[np.ix_(a, b)], lat[a], lon[b]


def coarse(z, step=STEP):
    ny, nx = (n // step * step for n in z.shape)
    blocks = z[:ny, :nx].reshape(ny // step, step, nx // step, step)
    seen = np.isfinite(blocks)
    total, count = np.where(seen, blocks, 0).sum((1, 3)), seen.sum((1, 3))
    return np.where(count > step * step / 2, total / np.maximum(count, 1), np.nan)


def centres(v, step=STEP):
    return v[:len(v) // step * step].reshape(-1, step).mean(1)


def land_of_the_us(lat, lon):
    """1 where the middle of the cell lies in the United States."""
    mask = np.zeros((len(lat), len(lon)), "u1")
    dy, dx = lat[0] - lat[1], lon[1] - lon[0]
    for f in natural_earth("ne_50m_admin_0_countries"):
        if f["properties"].get("ADM0_A3") == "USA":
            for r in rings(f):
                p = np.column_stack([(r[:, 0] - lon[0]) / dx, (lat[0] - r[:, 1]) / dy])
                cv2.fillPoly(mask, [np.round(p * 256).astype("i4")], 1, shift=8)
    return mask.astype(bool)


def value_at(z, lat, lon, place):
    _, x, y = place
    return z[np.abs(lat - y).argmin(), np.abs(lon - x).argmin()]


def two_storms(end1, hours1, end2, hours2):
    (one, lat, lon), (two, _, _) = rain(end1, hours1), rain(end2, hours2)
    one, two, lat, lon = coarse(one), coarse(two), centres(lat), centres(lon)
    us = land_of_the_us(lat, lon)
    cell = (np.radians(abs(lat[0] - lat[1])) * 6371.007) ** 2 * np.cos(np.radians(lat))[:, None] * us
    a, b = one >= FIRST_MM, two >= SECOND_MM
    kind = np.where(a & b, 3, np.where(b, 2, np.where(a, 1, 0)))
    for text, where in (("first storm, at least %d mm" % FIRST_MM, a), ("second storm, at least %d mm" % SECOND_MM, b), ("both", a & b)):
        print(f"{text:<34}{(where * cell).sum():>10,.0f} km2 of land in the view")
    print(f"share of the second storm's area that was already wet: {100 * ((a & b) * cell).sum() / (b * cell).sum():.0f}%")
    both = a & b
    mean = lambda z: float((z * cell)[both].sum() / (both * cell).sum())
    print(f"where both count: {mean(one):.0f} mm on average, then {mean(two):.0f} mm")
    print(f"share of that land with less rain in the second storm: {100 * ((both & (two < one)) * cell).sum() / (both * cell).sum():.0f}%")
    for c in CITIES:
        print(f"{c[0]:<12}{value_at(one, lat, lon, c):>6.0f} mm, then {value_at(two, lat, lon, c):>4.0f} mm")
    for text, z in (("first", one), ("second", two)):
        z = np.where(us, z, 0)
        i, j = np.unravel_index(np.nanargmax(z), z.shape)
        print(f"most on land in the {text} storm: {z[i, j]:.0f} mm near {lat[i]:.2f} N, {-lon[j]:.2f} W")
    terra_map.LAND = "ne_50m_admin_1_states_provinces"     # outlines of the states
    grid_map("winter_storms.png", np.where(us, kind, 0), lat, lon, "Two storms on the same ground, December 2026", "NOAA MRMS, preliminary",
             classes={1: (f"first storm, {FIRST_MM} mm or more", "#9ecae1"), 2: (f"second storm, {SECOND_MM} mm or more", "#fdbe6f"),
                      3: ("both", "#c0392b")}, view=VIEW, points=CITIES)


if __name__ == "__main__":
    two_storms(*sys.argv[1:]) if len(sys.argv) == 5 else print(__doc__)
