Terra Geospatial research scripts
=================================

The research behind the reels of @terra_geospatial, free to download and use.
They read open data, calculate the figures and draw maps as PNG images.
They do not make videos.

Start
-----
1. Install Python 3.10 or newer from python.org.
2. Keep all the files in one folder and open a terminal there.
3. Install the libraries:

   python -m pip install numpy pandas scipy opencv-python-headless pyproj rasterio geopandas pyogrio netCDF4 xarray zarr gcsfs matplotlib

4. Run a script without arguments, or open it in an editor, to see what it can do. For example:

   python energy_and_co2.py solarrace

Scripts
-------
energy_and_co2.py
    Electricity, CO₂ and methane by country and year.
    Needs: pandas, matplotlib
power_plants.py
    Power plants of the world by fuel and capacity.
    Needs: numpy, pandas, matplotlib
ocean_depth.py
    How much seafloor would be dry if the sea fell.
    Needs: numpy, opencv, pyproj, matplotlib
forest_loss.py
    Tree cover loss since 2001, for any place on Earth.
    Needs: numpy, opencv, pyproj, rasterio, matplotlib
low_land.py
    Low land that connects to the sea.
    Needs: numpy, scipy, opencv, pyproj, rasterio, matplotlib
then_and_now.py
    Landsat 5 against Sentinel-2, and how lakes changed.
    Needs: numpy, opencv, pyproj, rasterio, matplotlib
satellite_relief.py
    A cloud-free satellite image with matching heights.
    Needs: numpy, opencv, pyproj, rasterio, matplotlib
plant_index.py
    Green cities, burned land and the seasons of plants.
    Needs: numpy, scipy, opencv, pyproj, rasterio, netCDF4, geopandas, matplotlib
land_and_water.py
    Mangroves, climate zones and the Aral Sea.
    Needs: numpy, rasterio, geopandas, matplotlib
sea_temperature.py
    Pacific heat, coral heat stress and Arctic sea ice.
    Needs: numpy, netCDF4, matplotlib
era5_climate.py
    World warming and the yearly path of the rain.
    Needs: numpy, xarray, zarr, gcsfs, matplotlib
air_quality.py
    How many people breathe dirty air.
    Needs: numpy, netCDF4, geopandas, pyogrio, rasterio, pyproj, matplotlib
coal_mine.py
    A mine disaster seen from space, and methane above India.
    Needs: numpy, opencv, pyproj, rasterio, matplotlib
weather_model.py
    The ozone hole, sunlight and wind.
    Needs: numpy, rasterio, matplotlib
winter_storms.py
    Where two storms brought rain to the same ground.
    Needs: numpy, opencv, matplotlib
terra_map.py
    Shared map drawing. Keep it in the same folder as the others.
    Needs: numpy, matplotlib
terra_geo.py
    Shared map and image readers. Keep it in the same folder as the others.
    Needs: numpy, opencv, pyproj, rasterio

What has been tested
--------------------
Run from start to finish with real data before publishing: energy_and_co2.py, power_plants.py, ocean_depth.py, winter_storms.py, terra_map.py.
The others are cleaned versions of the code used for the reels. Their calculations were
tested with made-up data and their download addresses were checked, but they have not yet
been run from start to finish in this form. If something fails, please tell us.

Good to know
------------
Some scripts download several gigabytes. Downloads are kept in a folder called data.
Results can differ slightly from the articles when a data provider updates its files.
Each script names its data source. Please credit those sources, and follow their terms, when you publish.

Terra Geospatial, Chattiparamba, Malappuram 676 504, Kerala, India
https://terrageospatial.in/blog/
