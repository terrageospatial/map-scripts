"""Electricity, CO2 and methane by country and year, as tables and world maps.

Data:  Our World in Data energy and CO2 datasets (CC BY), which are built on Ember,
       the Energy Institute, the Global Carbon Project and Jones et al.
       https://github.com/owid/energy-data   https://github.com/owid/co2-data
Needs: pip install pandas numpy matplotlib   (and terra_map.py)

Run:   python energy_and_co2.py               list the topics
       python energy_and_co2.py solarrace     print one topic, save solarrace.csv and solarrace.png
                                             (a map of the last year)
       python energy_and_co2.py all           do every topic

The files are downloaded once into ./data and reused. Delete them to get newer numbers,
which will then differ a little from the figures in the articles.
"""
import os
import sys
import urllib.request

import pandas as pd

from terra_map import country_map

URL = {
    "energy": "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv",
    "co2": "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
}

# topic: (dataset, columns, countries, first year, last year)
# countries None = every country, ranked by the last year
TOPICS = {
    "co2history": ("co2", ["co2"], None, 1850, 2024),
    "co2person": ("co2", ["co2_per_capita"],
                  ["World", "United States", "Germany", "China", "Portugal", "India", "Nigeria"], 1960, 2024),
    "renewables": ("energy", ["renewables_share_elec"],
                   ["World", "Portugal", "United Kingdom", "China", "India", "United States", "Brazil"], 2000, 2025),
    "coal": ("energy", ["coal_share_elec"],
             ["World", "United Kingdom", "Portugal", "Greece", "Germany", "United States", "China"], 2000, 2025),
    "solarrace": ("energy", ["solar_electricity"], None, 2010, 2025),
    "indiapower": ("energy", ["coal_share_elec", "renewables_share_elec", "solar_share_elec"], ["India"], 2000, 2025),
    "crossover": ("energy", ["coal_share_elec", "renewables_share_elec", "solar_share_elec"], ["World"], 2000, 2025),
    "cleanpower": ("energy", ["renewables_share_elec"], None, 2000, 2024),
    "windshare": ("energy", ["wind_share_elec"], None, 2000, 2024),
    "portugal": ("energy", ["coal_share_elec", "renewables_share_elec"], ["Portugal"], 2000, 2025),
    "elecgap": ("energy", ["per_capita_electricity"], None, 2000, 2023),
    "nuclear": ("energy", ["nuclear_share_elec"], None, 1990, 2024),
    "ukcoal": ("energy", ["coal_share_elec"], ["United Kingdom", "United States", "Germany"], 2000, 2025),
    "methane": ("co2", ["methane"], None, 1990, 2024),
    "co2globe": ("co2", ["co2"], None, 1950, 2025),
    "peremit": ("co2", ["co2_per_capita"], ["United States", "China", "World", "India"], 1990, 2025),
    "cumulative": ("co2", ["cumulative_co2"], None, 1900, 2025),
    "fossilstack": ("co2", ["coal_co2", "oil_co2", "gas_co2", "cement_co2", "co2"], ["World"], 1950, 2025),
}


SHARE, SMALL, TONS = (5, 10, 20, 40, 60, 80), (1, 5, 10, 20, 30, 40), (1, 10, 50, 100, 500, 1000, 5000)
# measure: (name on the map, class limits)
MEASURES = {
    "co2": ("CO2, million tonnes", TONS),
    "coal_co2": ("CO2 from coal, million tonnes", TONS),
    "methane": ("Methane, million tonnes of CO2 equivalent", (1, 10, 50, 100, 500, 1000)),
    "cumulative_co2": ("CO2 since records began, million tonnes", (100, 1000, 5000, 20000, 100000, 300000)),
    "co2_per_capita": ("CO2, tonnes a person", (1, 2, 4, 6, 10, 15, 20)),
    "solar_electricity": ("Electricity from sunlight, TWh", (0.1, 1, 10, 50, 100, 500)),
    "per_capita_electricity": ("Electricity, kWh a person", (250, 1000, 2500, 5000, 10000, 20000)),
    "renewables_share_elec": ("Renewables, % of electricity", SHARE),
    "coal_share_elec": ("Coal, % of electricity", SHARE),
    "nuclear_share_elec": ("Nuclear, % of electricity", SHARE),
    "wind_share_elec": ("Wind, % of electricity", SMALL),
}


def load(name):
    path = os.path.join("data", os.path.basename(URL[name]))
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True)
        print("downloading", URL[name])
        urllib.request.urlretrieve(URL[name], path)
    return pd.read_csv(path)


def table(topic, data=None):
    """One row per year, one column per country (or per measure for a single place)."""
    name, columns, places, first, last = TOPICS[topic]
    d = load(name) if data is None else data
    d = d[(d.year >= first) & (d.year <= last)]
    if places is None:
        # real countries only: groups such as "Asia" have no three-letter ISO code
        d = d[(d.iso_code.str.len() == 3) | (d.country == "World")]
    else:
        d = d[d.country.isin(places)]
    if len(columns) > 1:
        return d.set_index("year")[columns]
    t = d.pivot(index="year", columns="country", values=columns[0])
    # a country that has not reported yet keeps its last value for at most three years
    filled = t.ffill(limit=3)
    order = filled.iloc[-1].sort_values(ascending=False).index
    return filled[order]


def world_map(topic):
    """Map of the first measure of a topic: each country's newest value of the last four years."""
    name, columns, _, _, last = TOPICS[topic]
    d = load(name)
    d = d[(d.year > last - 4) & (d.year <= last) & (d.iso_code.str.len() == 3)].dropna(subset=[columns[0]])
    values = d.sort_values("year").groupby("iso_code")[columns[0]].last().to_dict()
    label, levels = MEASURES[columns[0]]
    country_map(topic + ".png", values, f"{label}, {last}", "Our World in Data (CC BY)", label, levels)


def main(topic):
    t = table(topic)
    t.to_csv(topic + ".csv")
    world_map(topic)
    print("\n==", topic, TOPICS[topic][1], "==")
    last = t.index[-1]
    if len(TOPICS[topic][1]) > 1:
        print(t.iloc[[0, -1]].round(2).to_string())
        return
    world = t["World"] if "World" in t else None
    for country in t.columns[:12]:
        line = f"{country:28s} {t[country].iloc[0]:12.2f} -> {t[country].iloc[-1]:12.2f}"
        if world is not None and TOPICS[topic][1][0] in ("co2", "methane", "cumulative_co2", "solar_electricity"):
            line += f"   {100 * t[country].iloc[-1] / world.iloc[-1]:5.1f}% of the world"
        print(line)
    print("years", t.index[0], "to", last, "| countries", t.iloc[-1].notna().sum())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        print("Topics:", ", ".join(TOPICS))
    else:
        for topic in (TOPICS if sys.argv[1] == "all" else sys.argv[1:]):
            main(topic)
