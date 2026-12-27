"""Shared readers for the Terra Geospatial research scripts.

Area       a square map area around a point, in an equal-area projection
elevation  heights from Terrain Tiles (Mapzen, AWS open data)
sentinel2  cloud-masked Sentinel-2 L2A composite (Copernicus, AWS open data)
landsat5   Landsat 5 top-of-atmosphere composite (USGS/NASA, Google public data)
copernicus_dem   Copernicus GLO-30 surface heights (ESA, AWS open data)

Every source is open and needs no account or key. Downloads are cached in ./data.

Needs: pip install numpy opencv-python-headless pyproj rasterio
"""
import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request

import cv2
import numpy as np
from pyproj import CRS, Transformer

CACHE = "data"
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "3")
os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")

S2 = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
GOOGLE = "https://storage.googleapis.com/"


def get(url, tries=4):
    """Download with a disk cache."""
    path = os.path.join(CACHE, "http", hashlib.md5(url.encode()).hexdigest())
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "terra-research/1.0"})
            body = urllib.request.urlopen(req, timeout=60).read()
            break
        except urllib.error.HTTPError as e:
            if e.code in (403, 404) or k == tries - 1:
                raise
        except Exception:
            if k == tries - 1:
                raise
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(body)
    return body


class Area:
    """Local map area centred on lon, lat. Sizes in km, n pixels a side, row 0 is north."""

    def __init__(self, lon, lat, km, n=2048):
        self.lon, self.lat, self.w, self.h = lon, lat, km, km
        self.nx = self.ny = n
        self.px = km / n
        self.crs = CRS.from_proj4(f"+proj=laea +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=km")
        self.to_xy = Transformer.from_crs(4326, self.crs, always_xy=True)
        self.to_ll = Transformer.from_crs(self.crs, 4326, always_xy=True)

    def ll(self):
        """Longitude and latitude of every pixel centre."""
        v = (np.arange(self.nx) + 0.5) * self.px - self.w / 2
        x, y = np.meshgrid(v, -v)
        return self.to_ll.transform(x, y)

    @property
    def transform(self):
        from rasterio.transform import from_origin
        return from_origin(-self.w / 2, self.h / 2, self.px, self.px)

    def km2(self, mask):
        """Area covered by a true/false mask. The projection is equal-area, so pixels count the same."""
        return float(np.count_nonzero(mask)) * self.px ** 2


def read_warped(url, area, how="bilinear", nodata=0, **kw):
    """Read only the part of a remote GeoTIFF that covers the area, on the area's own grid."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    with rasterio.open("/vsicurl/" + url) as d, WarpedVRT(
            d, crs=area.crs, transform=area.transform, width=area.nx, height=area.ny,
            resampling=getattr(Resampling, how), nodata=nodata, **kw) as v:
        return v.read(1)


def save_tif(path, array, area):
    """Write one or more bands as a GeoTIFF that opens in QGIS."""
    import rasterio
    a = array if array.ndim == 3 else array[None]
    with rasterio.open(path, "w", driver="GTiff", width=area.nx, height=area.ny, count=len(a),
                       dtype=a.dtype, crs=area.crs, transform=area.transform, compress="deflate") as d:
        d.write(a)
    print("saved", path)


def masked_percentile(stack, bad, q):
    """Percentile over time for each pixel, leaving out masked dates.

    stack: (dates, rows, columns), 0 means no data. Where every date is masked, the
    masked values are used so that the picture has no holes.
    """
    empty = stack == 0
    bad = np.where(bad.all(0)[None], empty, bad | empty)
    v = np.sort(np.where(bad, np.iinfo("u2").max, stack.astype("u2")), 0)
    n = (~bad).sum(0)
    k = (q * np.maximum(n - 1, 0) + 0.5).astype(int)
    out = np.take_along_axis(v, k[None], 0)[0]
    return np.where(n > 0, out, 0).astype("u2")


# ---------------------------------------------------------------- elevation
def terrain_tile(z, x, y):
    b = get(f"https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{z}/{x % (1 << z)}/{y}.png")
    i = cv2.imdecode(np.frombuffer(b, "u1"), 1).astype("f4")
    return i[..., 2] * 256 + i[..., 1] + i[..., 0] / 256 - 32768


def elevation(area, zoom=None):
    """Height in metres for every pixel of the area."""
    lo, la = area.ll()
    if zoom is None:
        zoom = math.ceil(math.log2(156543 * math.cos(math.radians(area.lat)) / (area.px * 1000)))
        zoom = int(np.clip(zoom, 0, 13))
    n = 256 * (1 << zoom)
    px = (lo + 180) / 360 * n
    py = (1 - np.arcsinh(np.tan(np.radians(la))) / np.pi) / 2 * n
    x0, x1, y0, y1 = (int(v // 256) for v in (px.min(), px.max(), py.min(), py.max()))
    with cf.ThreadPoolExecutor(16) as ex:
        t = list(ex.map(lambda a: terrain_tile(zoom, *a),
                        [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]))
    nx = x1 - x0 + 1
    m = np.vstack([np.hstack(t[k * nx:(k + 1) * nx]) for k in range(y1 - y0 + 1)])
    return cv2.remap(m, (px - x0 * 256 - 0.5).astype("f4"), (py - y0 * 256 - 0.5).astype("f4"),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def copernicus_dem(area):
    """Copernicus GLO-30 heights. It is a surface model: buildings and trees count as height."""
    lo, la = area.ll()
    tiles = sorted({(int(np.floor(b)), int(np.floor(a)))
                    for a, b in zip(lo[::32, ::32].ravel(), la[::32, ::32].ravel())}
                   | {(int(np.floor(la[i, j])), int(np.floor(lo[i, j]))) for i in (0, -1) for j in (0, -1)})
    out = np.full((area.ny, area.nx), -9999, "f4")
    for north, east in tiles:
        name = (f"Copernicus_DSM_COG_10_{'N' if north >= 0 else 'S'}{abs(north):02d}_00_"
                f"{'E' if east >= 0 else 'W'}{abs(east):03d}_00_DEM")
        try:
            v = read_warped(f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif", area, nodata=-9999)
        except Exception:
            print("no height tile", name, "(open sea has none)")
            continue
        out = np.where((out == -9999) & (v != -9999), v, out)
    out[out == -9999] = 0
    return out


# ---------------------------------------------------------------- Sentinel-2
def s2_tile(lon, lat, shift=0):
    """Name of the 100 km grid square (MGRS) of a point, in its own UTM zone or the next one."""
    zone = int((lon + 180) // 6) % 60 + 1 + shift
    zone = (zone - 1) % 60 + 1
    x, y = Transformer.from_crs(4326, (32600 if lat >= 0 else 32700) + zone, always_xy=True).transform(lon, lat)
    if not 1e5 <= x < 9e5:
        return None
    column = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")[(zone - 1) % 3][int(x // 1e5) - 1]
    row = "ABCDEFGHJKLMNPQRSTUV"[(int(y // 1e5) + (5 if zone % 2 == 0 else 0)) % 20]
    return f"{zone:02d}{'CDEFGHJKLMNPQRSTUVWXX'[int((lat + 80) // 8)]}{column}{row}"


def s2_tiles(area):
    """Grid squares that touch the area: {name: other names under which that ground may be stored}.

    The other names are the next UTM zones and, near a border between two latitude bands,
    the same square with the letter of the other band."""
    lo, la = area.ll()
    k = max(1, area.ny // 24)
    out = {}
    for a, b in zip(lo[::k, ::k].ravel(), la[::k, ::k].ravel()):
        t = s2_tile(a, b)
        bands = {t[:2] + "CDEFGHJKLMNPQRSTUVWXX"[int((min(max(b + d, -80), 83.9) + 80) // 8)] + t[3:] for d in (-1, 1)}
        out.setdefault(t, set()).update((bands | {s2_tile(a, b, -1), s2_tile(a, b, 1)}) - {None, t})
    return out


def s2_scenes(tile, year, month):
    prefix = f"sentinel-s2-l2a-cogs/{int(tile[:2])}/{tile[2]}/{tile[3:]}/{year}/{month}/"
    try:
        s = get(f"{S2}?list-type=2&delimiter=/&prefix={prefix}").decode()
    except Exception:
        return []
    out = []
    for n in sorted(set(re.findall(r"(S2[ABC]_\w+_L2A)/", s))):
        try:
            p = json.loads(get(f"{S2}{prefix}{n}/{n}.json"))["properties"]
            out.append(dict(path=prefix + n, tile=tile, cloud=p.get("eo:cloud_cover", 100),
                            empty=p.get("s2:nodata_pixel_percentage", 0) or 0, date=p["datetime"][:10]))
        except Exception:
            continue
    return out


def sentinel2(area, months, bands=("B04", "B03", "B02"), keep=4, max_cloud=30, q=0.5):
    """Composite of the clearest scenes. months: list of (year, month).

    Clouds, cloud shadow and thin cirrus are removed with the scene classification layer.
    Returns {band: reflectance x 10000} and the list of dates.
    """
    squares = s2_tiles(area)
    tiles = sorted(squares)
    with cf.ThreadPoolExecutor(8) as ex:
        scenes = lambda names: [s for part in ex.map(lambda a: s2_scenes(*a), [(t, y, m) for t in names for y, m in months])
                                for s in part]
        found = scenes(tiles)
        # beside a zone border some squares do not exist, the next zone covers that ground
        missing = set(tiles) - {s["tile"] for s in found}
        extra = sorted(set().union(*(squares[t] for t in missing)) - set(tiles)) if missing else []
        found += scenes(extra)
    tiles += extra
    found = [s for s in found if s["cloud"] <= max_cloud]
    use, rest = [], []
    for t in tiles:
        # few clouds first, then scenes that fill more of the square
        order = sorted([s for s in found if s["tile"] == t], key=lambda s: s["cloud"] + 0.6 * s["empty"])
        use += order[:keep]
        rest += order[keep:]
    if not use:
        raise SystemExit("no scene is clear enough: raise max_cloud or add months")
    print("Sentinel-2:", len(found), "scenes found,", len(use), "used")

    def read(s):
        url = f"{S2}{s['path']}/"
        return [read_warped(url + "SCL.tif", area, "nearest")] + [read_warped(url + b + ".tif", area) for b in bands]

    with cf.ThreadPoolExecutor(4) as ex:
        got = list(ex.map(read, use))
    # one orbit does not always fill a square: look for scenes that cover the gaps
    gap = np.all([g[0] == 0 for g in got], axis=0)
    tried = {}
    for s in sorted(rest, key=lambda s: s["cloud"]):
        if gap.mean() < 0.0005:
            break
        # scenes of one orbit leave the same part empty: try only the clearest of each kind
        kind = (s["tile"], round(s["empty"] / 10))
        tried[kind] = tried.get(kind, 0) + 1
        if tried[kind] > 4:
            continue
        scene = read_warped(f"{S2}{s['path']}/SCL.tif", area, "nearest")
        clear = gap & ~np.isin(scene, (0, 1, 3, 8, 9, 10))
        if clear.sum() > 0.1 * gap.sum():
            got.append(read(s))
            use.append(s)
            gap &= ~clear
    cloud = np.stack([cv2.dilate(np.isin(g[0], (1, 3, 8, 9, 10)).astype("u1"), np.ones((9, 9))) | (g[0] == 0)
                      for g in got]).astype(bool)
    out = {b: masked_percentile(np.stack([g[i + 1] for g in got]), cloud, q) for i, b in enumerate(bands)}
    return out, sorted({s["date"] for s in use})


# ---------------------------------------------------------------- Landsat 5
def landsat5(area, path_rows, years, months, bands=(3, 2, 1), keep=3, max_cloud=20, q=0.4):
    """Top-of-atmosphere reflectance x 10000 from the clearest Landsat 5 scenes.

    Bands: 1 blue, 2 green, 3 red, 4 near infrared. Returns {band: array} and dates.
    """
    use = []
    for p, r in path_rows:
        prefixes, token = [], ""
        while True:
            u = (f"{GOOGLE}storage/v1/b/gcp-public-data-landsat/o?prefix=LT05/01/{p:03d}/{r:03d}/"
                 f"&delimiter=/&maxResults=1000" + (f"&pageToken={token}" if token else ""))
            j = json.loads(get(u))
            prefixes += j.get("prefixes", [])
            token = j.get("nextPageToken")
            if not token:
                break
        scenes = []
        for f in prefixes:
            name = f.strip("/").split("/")[-1]
            day = name.split("_")[3]
            if int(day[:4]) not in years or int(day[4:6]) not in months or "L1GS" in name:
                continue
            try:
                text = get(f"{GOOGLE}gcp-public-data-landsat/{f}{name}_MTL.txt").decode()
                value = lambda k: float(re.search(k + r" = (\S+)", text)[1])
                scenes.append(dict(base=f"{GOOGLE}gcp-public-data-landsat/{f}{name}", text=text, value=value,
                                   cloud=value("CLOUD_COVER"), sun=value("SUN_ELEVATION"), date=day))
            except Exception:
                continue
        use += sorted([s for s in scenes if s["cloud"] <= max_cloud], key=lambda s: s["cloud"])[:keep]
    if not use:
        raise SystemExit("no Landsat scene is clear enough: raise max_cloud or widen the years")
    print("Landsat 5:", [(s["date"], s["cloud"]) for s in use])

    def read(s):
        out = []
        for b in bands:
            raw = read_warped(f"{s['base']}_B{b}.TIF", area, "cubic", src_nodata=0).astype("f4")
            gain = float(re.search(rf"REFLECTANCE_MULT_BAND_{b} = (\S+)", s["text"])[1])
            offset = float(re.search(rf"REFLECTANCE_ADD_BAND_{b} = (\S+)", s["text"])[1])
            r = (raw * gain + offset) / np.sin(np.radians(s["sun"]))
            out.append(np.where(raw > 0, r.clip(0.001, 1.6) * 1e4, 0).astype("u2"))
        return np.stack(out)

    with cf.ThreadPoolExecutor(4) as ex:
        got = np.stack(list(ex.map(read, use)))
    bad = np.zeros((len(got), area.ny, area.nx), bool)
    return {b: masked_percentile(got[:, i], bad, q) for i, b in enumerate(bands)}, sorted(s["date"] for s in use)


def water_index(green, nir):
    """NDWI (McFeeters): above 0 is open water."""
    g, n = green.astype("f4"), nir.astype("f4")
    return (g - n) / (g + n + 1)
