"""Count power plants and add up their capacity on a half-degree grid.

Data:  Global Power Plant Database v1.3, World Resources Institute, 2021 (CC BY 4.0)
       https://github.com/wri/global-power-plant-database
       The database is no longer updated, so plants built after 2021 are missing.
Needs: pip install numpy pandas matplotlib   (and terra_map.py)

Run:   python power_plants.py coal
       python power_plants.py hydro
       python power_plants.py solarwind

Prints the totals and the ten largest countries and cells, and saves the grid as a CSV
file and as a world map (PNG).
"""
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

from terra_map import point_map

URL = ("https://raw.githubusercontent.com/wri/global-power-plant-database/master/"
       "output_database/global_power_plant_database.csv")
FUELS = {"coal": ["Coal"], "hydro": ["Hydro"], "solarwind": ["Solar", "Wind"]}


def load():
    path = os.path.join("data", "global_power_plant_database.csv")
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True)
        print("downloading", URL)
        urllib.request.urlretrieve(URL, path)
    return pd.read_csv(path, low_memory=False)


def grid(plants, cell=0.5):
    """Sum of capacity (MW) in every cell, addressed by the cell centre."""
    p = plants.assign(
        lat=(np.floor(plants.latitude / cell) + 0.5) * cell,
        lon=(np.floor(plants.longitude / cell) + 0.5) * cell,
    )
    g = p.groupby(["lat", "lon"]).agg(capacity_mw=("capacity_mw", "sum"), plants=("capacity_mw", "size"))
    return g.sort_values("capacity_mw", ascending=False).reset_index()


def main(kind):
    d = load()
    p = d[d.primary_fuel.isin(FUELS[kind])]
    print(f"{kind}: {len(p):,} plants, {p.capacity_mw.sum() / 1000:,.0f} GW")
    print(p.primary_fuel.value_counts().to_string())
    c = p.groupby("country_long").agg(gw=("capacity_mw", lambda v: v.sum() / 1000), plants=("capacity_mw", "size"))
    print("\nLargest countries\n", c.sort_values("gw", ascending=False).head(10).round(1).to_string())
    print("\nLargest single plants\n",
          p.nlargest(5, "capacity_mw")[["name", "country_long", "capacity_mw"]].to_string(index=False))
    g = grid(p)
    print("\nLargest cells\n", g.head(10).to_string(index=False))
    g.to_csv(f"power_plants_{kind}.csv", index=False)
    name = {"coal": "Coal", "hydro": "Hydropower", "solarwind": "Solar and wind"}[kind]
    point_map(f"power_plants_{kind}.png", g.lon, g.lat, g.capacity_mw / 1000, f"{name} plants of the world",
              "Global Power Plant Database v1.3, WRI (CC BY 4.0)", "GW", (1, 5, 10))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in FUELS:
        print(__doc__)
    else:
        main(sys.argv[1])
