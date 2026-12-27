"""Shared map drawing for the Terra Geospatial research scripts. It makes still PNG maps.

area_map      classes or values on a square local area, with a scale bar
image_map     a satellite image on a square local area
grid_map      a latitude and longitude grid, as a world, regional or polar map
country_map   one value for each country
point_map     circles sized by value, on a world map

World maps use the Equal Earth projection and polar maps an equal-area one, so sizes can
be compared. Coasts and countries come from Natural Earth (public domain). Country maps use
its India edition, which draws borders as the Government of India does. For another view,
change COUNTRIES to one of the other files in the same Natural Earth folder.

Needs: pip install numpy matplotlib
"""
import json
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Circle, Patch, Rectangle

NATURAL_EARTH = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
LAND = "ne_110m_land"
COUNTRIES = "ne_10m_admin_0_countries_ind"
INK, SOFT, NONE = "#1b2a2f", "#5d6b70", "#dcdfe0"
NAMES = {"westernghats": "Western Ghats", "grandcanyon": "Grand Canyon", "maunaloa": "Mauna Loa",
         "moreno": "Perito Moreno Glacier", "terraces": "Ifugao rice terraces", "bingham": "Bingham Canyon mine",
         "gangotri": "Gangotri Glacier", "everest": "Everest and Khumbu", "aletsch": "Aletsch Glacier",
         "atacama": "Atacama salt flat", "ngorongoro": "Ngorongoro Crater", "mead": "Lake Mead",
         "urmia": "Lake Urmia", "columbia": "Columbia Glacier", "sthelens": "Mount St. Helens", "vegas": "Las Vegas",
         "deadsea": "Dead Sea", "poopo": "Lake Poopó", "gorges": "Three Gorges", "santacruz": "Santa Cruz, Bolivia",
         "chaco": "Gran Chaco", "kalimantan": "Central Kalimantan, Borneo", "arunachal": "Assam and Arunachal",
         "madagascar": "Masoala, Madagascar", "rondonia": "Rondônia, Brazil", "xingu": "Xingu, Brazil",
         "riau": "Riau, Sumatra", "cambodia": "Prey Lang, Cambodia", "alexandria": "Alexandria and the Nile Delta"}


def nice(name):
    """A place name for the map title."""
    return NAMES.get(name) or name.replace("_", " ").capitalize()


# ---------------------------------------------------------------- page
def page(title, source, size=(10, 6.2)):
    fig = plt.figure(figsize=size, facecolor="white")
    ax = fig.add_axes([0.04, 0.13, 0.92, 0.76])
    fig.text(0.04, 0.945, title, fontsize=16, weight="bold", color=INK, va="center")
    fig.text(0.04, 0.03, f"Data: {source}. Map: Terra Geospatial research scripts, terrageospatial.in/blog",
             fontsize=7.5, color=SOFT)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def finish(fig, path):
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved", path)


def colour_scale(cmap, levels):
    """Classed colours. Values below the first or above the last level get the end colours."""
    colours = plt.get_cmap(cmap)
    return colours, BoundaryNorm(levels, colours.N, extend="both")


def bar(fig, ax, artist, label, levels):
    b = fig.colorbar(artist, ax=ax, orientation="horizontal", fraction=0.035, pad=0.03, aspect=45, ticks=levels)
    b.ax.set_xticklabels([f"{v:,g}" for v in levels])
    b.set_label(label, color=INK, fontsize=9)
    b.ax.tick_params(labelsize=8, colors=SOFT)
    b.outline.set_visible(False)


# ---------------------------------------------------------------- local areas
def _area_page(area, title, source):
    fig, ax = page(title, source, (8, 9))
    half = area.w / 2
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    # scale bar: a round length close to a quarter of the width
    steps = np.array([1, 2, 5, 10, 20, 25, 50, 100, 200, 500])
    km = steps[np.abs(steps - area.w / 4).argmin()]
    x, y = half - area.w * 0.04 - km, -half + area.w * 0.035
    ax.add_patch(Rectangle((x - area.w * 0.02, y - area.w * 0.015), km + area.w * 0.04, area.w * 0.065,
                           color="white", alpha=0.85, lw=0, zorder=5))
    ax.plot([x, x + km], [y, y], color=INK, lw=3, solid_capstyle="butt", zorder=6)
    ax.text(x + km / 2, y + area.w * 0.012, f"{km} km", ha="center", va="bottom", fontsize=9, color=INK, zorder=6)
    ns, ew = "N" if area.lat >= 0 else "S", "E" if area.lon >= 0 else "W"
    fig.text(0.96, 0.905, f"centre {abs(area.lat):.2f}° {ns}, {abs(area.lon):.2f}° {ew}, north is up",
             fontsize=8, color=SOFT, ha="right")
    return fig, ax, (-half, half, -half, half)


def stretch(bands, low=1, high=99):
    """Reflectance bands (red, green, blue) to a picture, cut at the darkest and brightest percent."""
    a = np.stack(bands, -1).astype("f4")
    seen = a[(a > 0).all(-1)]
    if not len(seen):
        return np.ones_like(a)
    lo, hi = np.percentile(seen, low), np.percentile(seen, high)
    out = ((a - lo) / max(hi - lo, 1)).clip(0, 1)
    # lift dark scenes, such as forest below snow, more than bright ones
    middle = float(np.clip(np.median(out), 0.02, 0.9))
    out = out ** float(np.clip(np.log(0.38) / np.log(middle), 0.45, 0.75))
    out[(a == 0).all(-1)] = 1
    return out


def hillshade(z, pixel_m, azimuth=315, altitude=45):
    dy, dx = np.gradient(z.astype("f4"), pixel_m)
    slope, aspect = np.arctan(np.hypot(dx, dy)), np.arctan2(-dx, dy)
    a, h = np.radians(azimuth), np.radians(altitude)
    return (np.sin(h) * np.cos(slope) + np.cos(h) * np.sin(slope) * np.cos(a - aspect)).clip(0, 1)


def image_map(path, bands, area, title, source):
    fig, ax, box = _area_page(area, title, source)
    ax.imshow(stretch(bands), extent=box)
    finish(fig, path)


def area_map(path, a, area, title, source, classes=None, label="", cmap="viridis", levels=None, base=None):
    """classes: {number: (name, colour)}, or levels and a colour map for measured values.

    base: one image band to show in grey below the classes. Measured values are heights, so
    they get a hillshade.
    """
    fig, ax, box = _area_page(area, title, source)
    ax.add_patch(Rectangle((box[0], box[2]), area.w, area.w, color=NONE, lw=0, zorder=-1))
    if classes:
        if base is not None:
            ax.imshow(stretch([base] * 3), extent=box)
        rgba = np.zeros((*a.shape, 4))
        for k, (_, c) in classes.items():
            rgba[a == k] = matplotlib.colors.to_rgba(c)
        ax.imshow(rgba, extent=box, interpolation="nearest")
        fig.legend(handles=[Patch(color=c, label=n) for n, c in classes.values()], loc="lower left",
                   bbox_to_anchor=(0.035, 0.06), ncol=3, frameon=False, fontsize=9)
    else:
        colours, norm = colour_scale(cmap, levels)
        rgb = colours(norm(a))[..., :3] * (0.45 + 0.75 * hillshade(a, area.px * 1000))[..., None]
        ax.imshow(rgb.clip(0, 1), extent=box)
        bar(fig, ax, matplotlib.cm.ScalarMappable(norm, colours), label, levels)
    finish(fig, path)


# ---------------------------------------------------------------- the world
def equal_earth(lon, lat):
    """Equal Earth projection (Savric, Patterson and Jenny, 2018)."""
    lam, t = np.radians(lon), np.arcsin(np.sqrt(3) / 2 * np.sin(np.radians(lat)))
    a, b, c, d = 1.340264, -0.081106, 0.000893, 0.003796
    t2, t6 = t * t, t ** 6
    x = 2 * np.sqrt(3) * lam * np.cos(t) / (3 * (a + 3 * b * t2 + t6 * (7 * c + 9 * d * t2)))
    return x, t * (a + b * t2 + t6 * (c + d * t2))


def polar(north):
    """Equal-area view from above a pole, with 0 degrees at the bottom (north) or top (south)."""
    def f(lon, lat):
        s = 1 if north else -1
        r = 2 * np.sin(np.radians(90 - s * np.asarray(lat, float)) / 2)
        lam = np.radians(lon)
        return r * np.sin(lam), -s * r * np.cos(lam)
    return f


def flat(middle):
    """Simple view for a region: degrees, with the width corrected at the middle latitude."""
    return lambda lon, lat: (np.asarray(lon) * np.cos(np.radians(middle)), np.asarray(lat))


def natural_earth(name):
    path = os.path.join("data", name + ".geojson")
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True)
        print("downloading", name)
        urllib.request.urlretrieve(NATURAL_EARTH + name + ".geojson", path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)["features"]


def rings(feature):
    g = feature["geometry"]
    parts = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
    return [np.array(p[0])[:, :2] for p in parts]


def _outline(ax, project, **style):
    for f in natural_earth(LAND):
        for r in rings(f):
            ax.plot(*project(r[:, 0], r[:, 1]), **style)


def _globe(ax):
    v = np.linspace(-90, 90, 181)
    x, y = equal_earth(np.r_[np.full(181, -180), np.full(181, 180)], np.r_[v, v[::-1]])
    ax.fill(x, y, color="#eef2f3", lw=0, zorder=0)
    ax.set_xlim(x.min() * 1.01, x.max() * 1.01)
    ax.set_ylim(y.min() * 1.01, y.max() * 1.01)


def _edges(v):
    m = (v[1:] + v[:-1]) / 2
    return np.r_[v[0] - (m[0] - v[0]), m, v[-1] + (v[-1] - m[-1])]


def grid_map(path, z, lat, lon, title, source, label="", levels=None, cmap="viridis", view="world", classes=None,
             points=()):
    """z has one row per latitude and one column per longitude, as cell centres in degrees.

    classes: {number: (name, colour)} instead of label, levels and cmap.
    view: "world", "north" or "south" (down to 40 degrees), or (west, south, east, north).
    points: places to mark, as (name, longitude, latitude).
    """
    z, lat, lon = np.asarray(z, "f4"), np.asarray(lat, float), (np.asarray(lon, float) + 180) % 360 - 180
    k = max(1, len(lon) // 1800)                       # a finer grid than this cannot be seen
    i, j = np.argsort(lat)[::k], np.argsort(lon)[::k]
    lat, lon, z = lat[i], lon[j], z[np.ix_(i, j)]
    fig, ax = page(title, source, (10, 6.2) if view == "world" else (8, 9))
    if view == "world":
        project = equal_earth
        _globe(ax)
    elif view in ("north", "south"):
        project = polar(view == "north")
        keep = lat > 38 if view == "north" else lat < -38
        lat, z = lat[keep], z[keep]
        r = 2 * np.sin(np.radians(50) / 2)
        ax.set_xlim(-r, r)
        ax.set_ylim(-r, r)
    else:
        w, s, e, n = view
        project = flat((s + n) / 2)
        a, b = (lat > s - 1) & (lat < n + 1), (lon > w - 1) & (lon < e + 1)
        lat, lon, z = lat[a], lon[b], z[np.ix_(a, b)]
        ax.set_xlim(*project(np.array([w, e]), 0)[0])
        ax.set_ylim(s, n)
    if classes:
        colours = ListedColormap([c for _, c in classes.values()])
        norm = BoundaryNorm([k - 0.5 for k in classes] + [max(classes) + 0.5], len(classes))
        z = np.where(np.isin(z, list(classes)), z, np.nan)
    else:
        colours, norm = colour_scale(cmap, levels)
    east, north = _edges(lon).clip(-180, 180), _edges(lat).clip(-90, 90)
    if east[-1] - east[0] > 359:                       # close the seam in the Pacific
        east[0], east[-1] = -180, 180
    x, y = project(*np.meshgrid(east, north))
    m = ax.pcolormesh(x, y, np.ma.masked_invalid(z), cmap=colours, norm=norm, rasterized=True)
    _outline(ax, project, color=INK, lw=0.6)
    for name, a, b in points:
        px, py = project(np.array(a), np.array(b))
        ax.plot(px, py, "o", ms=7, mfc="white", mec=INK, mew=1.5, zorder=8)
        ax.annotate(name, (px, py), (8, 8), textcoords="offset points", fontsize=11, weight="bold", color=INK, zorder=8,
                    bbox=dict(color="white", alpha=0.85, lw=0, pad=2))
    if view in ("north", "south"):
        edge = Circle((0, 0), r, transform=ax.transData, fill=False, color=SOFT, lw=0.8)
        ax.add_patch(edge)
        for part in [m, *ax.lines]:
            part.set_clip_path(edge)
    if classes:
        fig.legend(handles=[Patch(color=c, label=n) for n, c in classes.values()], loc="lower center",
                   bbox_to_anchor=(0.5, 0.06), ncol=len(classes), frameon=False, fontsize=9)
    else:
        bar(fig, ax, m, label, levels)
    finish(fig, path)


def country_map(path, values, title, source, label, levels, cmap="YlGnBu"):
    """values: {three-letter ISO code: number}. Countries without a value stay grey."""
    fig, ax = page(title, source)
    _globe(ax)
    colours, norm = colour_scale(cmap, levels)
    shapes, colour = [], []
    for f in natural_earth(COUNTRIES):
        p = f["properties"]
        code = next((p[k] for k in ("ISO_A3", "ISO_A3_EH", "ADM0_A3") if p.get(k) not in (None, "-99")), None)
        v = values.get(code)
        for r in rings(f):
            shapes.append(np.column_stack(equal_earth(r[:, 0], r[:, 1])))
            colour.append(NONE if v is None or v != v else colours(norm(v)))
    ax.add_collection(PolyCollection(shapes, facecolors=colour, edgecolors="white", linewidths=0.3))
    bar(fig, ax, matplotlib.cm.ScalarMappable(norm, colours), label + " (grey: no data)", levels)
    finish(fig, path)


def point_map(path, lon, lat, value, title, source, unit, examples, colour="#c2410c", biggest=110):
    """Circles whose area grows with the value. examples: values to show in the legend."""
    fig, ax = page(title, source)
    _globe(ax)
    for f in natural_earth(LAND):
        for r in rings(f):
            ax.fill(*equal_earth(r[:, 0], r[:, 1]), color=NONE, lw=0)
    value = np.asarray(value, float)
    size = lambda v: biggest * np.asarray(v, float) / value.max()
    order = np.argsort(-value)
    x, y = equal_earth(np.asarray(lon)[order], np.asarray(lat)[order])
    ax.scatter(x, y, s=size(value[order]), color=colour, alpha=0.45, lw=0)
    marks = [ax.scatter([], [], s=size(v), color=colour, alpha=0.6, lw=0, label=f"{v:,g} {unit}") for v in examples]
    fig.legend(handles=marks, loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=len(marks), frameon=False, fontsize=9)
    finish(fig, path)


def classes_grid(path, a, extent, classes, title, source):
    """Classes on a latitude and longitude grid. extent: west, east, south, north."""
    k = max(1, max(a.shape) // 2500)
    a = a[::k, ::k]
    fig, ax = page(title, source, (8, 9) if a.shape[0] * 1.3 > a.shape[1] else (10, 7))
    rgba = np.zeros((*a.shape, 4))
    rgba[...] = matplotlib.colors.to_rgba(NONE)
    for n, (_, c) in classes.items():
        rgba[a == n] = matplotlib.colors.to_rgba(c)
    ax.imshow(rgba, extent=extent, interpolation="nearest")
    ax.set_aspect(1 / np.cos(np.radians((extent[2] + extent[3]) / 2)))
    fig.legend(handles=[Patch(color=c, label=n) for n, c in classes.values()], loc="lower left",
               bbox_to_anchor=(0.035, 0.055), ncol=5, frameon=False, fontsize=9)
    finish(fig, path)


# colours of the main climate zones
ZONES = {1: ("tropical", "#1b7837"), 2: ("arid", "#e6ab02"), 3: ("temperate", "#7fbf7b"),
         4: ("cold", "#5e8fc7"), 5: ("polar", "#b9b3d6")}
