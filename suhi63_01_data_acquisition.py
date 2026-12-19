"""
SUHI_RHI_63 -- step 1: data acquisition and epoch composites.

Builds, for every city-region, the 120-m cell tables used by all later steps:

  data/<city>/cells_<epoch>.parquet   one row per 120-m land cell and epoch
  data/<city>/scenes.parquet          one row per clear warm-season Landsat scene
  data/<city>/power_daily.parquet     NASA POWER daily weather at the centre (1981-2025)
  data/city_regions.csv               name, lon, lat, radius_km, koppen zone, warm-season months

Sources (Methods; Data availability): Landsat Collection 2 Level-2 surface temperature and
reflectance (TM, ETM+, OLI, OLI-2), GHSL R2023A built-up surface/volume, degree of
urbanisation and population, Copernicus GLO-30 elevation, JRC Global Surface Water,
ESA WorldCover, the ETH global canopy-height model, ERA5 hourly fields and NASA POWER.

Requirements: an authenticated Google Earth Engine account (`earthengine authenticate`),
a Copernicus CDS key for ERA5 (`~/.cdsapirc`) and internet access. These calls cannot run
offline; the later steps read only the exported tables.
"""
import json, time
from pathlib import Path

import numpy as np
import pandas as pd

from suhi63_config import DATA, EPOCHS, YEARS, CELL_M, MIN_CLEAR_SCENE

try:
    import ee
except ImportError:          # the analysis steps do not need Earth Engine
    ee = None

# ------------------------------------------------------------------------ Landsat
L2 = {"LT04": "LANDSAT/LT04/C02/T1_L2", "LT05": "LANDSAT/LT05/C02/T1_L2",
      "LE07": "LANDSAT/LE07/C02/T1_L2", "LC08": "LANDSAT/LC08/C02/T1_L2", "LC09": "LANDSAT/LC09/C02/T1_L2"}
BANDS = {  # blue, green, red, nir, swir1, swir2, thermal
    "LT04": ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7", "ST_B6"],
    "LT05": ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7", "ST_B6"],
    "LE07": ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7", "ST_B6"],
    "LC08": ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST_B10"],
    "LC09": ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST_B10"]}
STD = ["blue", "green", "red", "nir", "swir1", "swir2", "lst"]


def _prep(img, sensor):
    """Scale Collection 2 L2 bands, mask with QA_PIXEL and add NDVI, MNDWI, albedo, emissivity."""
    qa = img.select("QA_PIXEL")
    bad = (qa.bitwiseAnd(1 << 0).neq(0)          # fill
           .Or(qa.bitwiseAnd(1 << 1).neq(0))     # dilated cloud
           .Or(qa.bitwiseAnd(1 << 2).neq(0))     # cirrus
           .Or(qa.bitwiseAnd(1 << 3).neq(0))     # cloud
           .Or(qa.bitwiseAnd(1 << 4).neq(0))     # shadow
           .Or(qa.bitwiseAnd(1 << 5).neq(0))     # snow
           .Or(qa.rightShift(8).bitwiseAnd(3).gte(2)))   # medium or high cloud confidence
    sr = img.select(BANDS[sensor][:6]).multiply(2.75e-05).add(-0.2)
    st = img.select(BANDS[sensor][6]).multiply(0.00341802).add(149.0)
    x = sr.addBands(st).rename(STD)
    ndvi = x.normalizedDifference(["nir", "red"]).rename("ndvi")
    mndwi = x.normalizedDifference(["green", "swir1"]).rename("mndwi")
    # Liang (2001) shortwave broadband albedo
    alb = x.expression("0.356*b + 0.130*r + 0.373*n + 0.085*s1 + 0.072*s2 - 0.0018",
                       {"b": x.select("blue"), "r": x.select("red"), "n": x.select("nir"),
                        "s1": x.select("swir1"), "s2": x.select("swir2")}).rename("albedo")
    emis = img.select("ST_EMIS").multiply(1e-4).rename("emis")
    return (x.addBands([ndvi, mndwi, alb, emis]).updateMask(bad.Not())
            .set({"sensor": sensor, "date": img.date().format("YYYY-MM-dd")}))


def landsat_collection(region, months, start, end):
    """All warm-season Collection 2 L2 scenes with >= 20 % clear land (Landsat 7 after
    2003 only when no other sensor flew)."""
    cols = []
    for sensor, cid in L2.items():
        c = (ee.ImageCollection(cid).filterBounds(region).filterDate(f"{start}-01-01", f"{end}-12-31")
             .filter(ee.Filter.calendarRange(min(months), max(months), "month"))
             .map(lambda im, s=sensor: _prep(im, s)))
        if sensor == "LE07":   # SLC-off: only when no TM/OLI scene that year
            c = c.filter(ee.Filter.Or(ee.Filter.date("1999-01-01", "2003-05-31"),
                                      ee.Filter.date("2012-01-01", "2013-04-30")))
        cols.append(c)
    col = cols[0]
    for c in cols[1:]:
        col = col.merge(c)

    def clear_frac(im):
        f = im.select("lst").mask().reduceRegion(ee.Reducer.mean(), region, CELL_M, maxPixels=1e10)
        return im.set("clear", f.get("lst"))
    return col.map(clear_frac).filter(ee.Filter.gte("clear", MIN_CLEAR_SCENE))


def static_layers(region, epoch_year):
    """GHSL, elevation, water, canopy and population at the epoch nearest to epoch_year."""
    ghsl_year = min([1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025], key=lambda y: abs(y - epoch_year))
    built = ee.Image(f"JRC/GHSL/P2023A/GHS_BUILT_S/{ghsl_year}").select("built_surface").divide(1e4).rename("built")
    vol = ee.Image(f"JRC/GHSL/P2023A/GHS_BUILT_V/{ghsl_year}").select("built_volume_total").rename("volume")
    smod = ee.Image(f"JRC/GHSL/P2023A/GHS_SMOD_V2-0/{ghsl_year}").select("smod_code").rename("smod")
    pop = ee.Image("JRC/GHSL/P2023A/GHS_POP/2020").select("population_count").rename("pop")
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic().rename("z")
    slope = ee.Terrain.slope(dem).rename("slope"); aspect = ee.Terrain.aspect(dem).rename("aspect")
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).rename("gsw")
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().rename("worldcover")
    ch = ee.Image("users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1").rename("tree_h")
    gfc = ee.Image("UMD/hansen/global_forest_change_2023_v1_11")
    lost = gfc.select("lossyear").gt(0).And(gfc.select("lossyear").add(2000).lte(epoch_year))
    canopy = gfc.select("treecover2000").divide(100).where(lost, 0).rename("canopy")
    return built.addBands([vol, smod, pop, dem, slope, aspect, gsw, wc, ch, canopy])


def export_epoch(city, region, months, epoch, folder="SUHI63"):
    """Median composite of the clear scenes of an epoch plus static layers, sampled to 120-m cells."""
    y0, y1 = EPOCHS[epoch]
    comp = landsat_collection(region, months, y0, y1).median()
    img = comp.addBands(static_layers(region, (y0 + y1) // 2)).addBands(ee.Image.pixelLonLat())
    fc = img.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject("EPSG:3857", None, CELL_M) \
        .sample(region=region, scale=CELL_M, geometries=False)
    task = ee.batch.Export.table.toDrive(fc, f"{city}_cells_{epoch}", folder, fileFormat="CSV")
    task.start(); return task


# ------------------------------------------------------------------------ weather
def nasa_power_daily(lat, lon, start="19810101", end="20251231"):
    """NASA POWER daily point data (MERRA-2 based): T2M_MAX, WS10M, GWETTOP, ALLSKY_SFC_SW_DWN, RH2M."""
    import requests
    url = ("https://power.larc.nasa.gov/api/temporal/daily/point?parameters="
           "T2M_MAX,WS10M,GWETTOP,ALLSKY_SFC_SW_DWN,RH2M&community=AG"
           f"&longitude={lon}&latitude={lat}&start={start}&end={end}&format=JSON")
    js = requests.get(url, timeout=120).json()["properties"]["parameter"]
    df = pd.DataFrame(js); df.index = pd.to_datetime(df.index, format="%Y%m%d")
    return df.replace(-999, np.nan)


def warm_season_months(power):
    """The three warmest calendar months of 1991-2020 daily maximum temperature."""
    clim = power.loc["1991":"2020", "T2M_MAX"].groupby(power.loc["1991":"2020"].index.month).mean()
    return sorted(clim.sort_values().index[-3:].tolist())


def era5_overpass(lat, lon, dates, hour_utc, out_nc):
    """ERA5 hourly 10-m wind, 2-m temperature and dew point, surface pressure and downward
    radiation at the overpass hour (Copernicus CDS)."""
    import cdsapi
    c = cdsapi.Client()
    c.retrieve("reanalysis-era5-single-levels", {
        "product_type": "reanalysis", "format": "netcdf",
        "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature",
                     "2m_dewpoint_temperature", "surface_pressure",
                     "surface_solar_radiation_downwards", "surface_thermal_radiation_downwards"],
        "date": [d.strftime("%Y-%m-%d") for d in dates], "time": f"{hour_utc:02d}:00",
        "area": [lat + 0.5, lon - 0.5, lat - 0.5, lon + 0.5]}, out_nc)
    return out_nc


def study_area(r):
    """City-region polygon: geoBoundaries ADM2/ADM3 units whose centroid lies within the radius or that
    overlap it by >= 40 %, dissolved and clipped to the circle (data/regions.geojson, one feature per
    city-region with a 'name' property). Falls back to the circle when the file is absent."""
    circle = ee.Geometry.Point([float(r.lon), float(r.lat)]).buffer(float(r.radius_km) * 1000)
    f = DATA / "regions.geojson"
    if f.exists():
        feats = [g for g in json.loads(f.read_text())["features"] if g["properties"].get("name") == r["name"]]
        if feats:
            return ee.Geometry(feats[0]["geometry"]).intersection(circle, 1)
    return circle


if __name__ == "__main__":
    meta = pd.read_csv(DATA / "city_regions.csv")
    if ee is None:
        raise SystemExit("Earth Engine is not installed; install earthengine-api and authenticate.")
    ee.Initialize()
    for _, r in meta.iterrows():
        (DATA / r["name"]).mkdir(exist_ok=True)
        power = nasa_power_daily(r.lat, r.lon); power.to_parquet(DATA / r["name"] / "power_daily.parquet")
        months = warm_season_months(power)
        region = study_area(r)
        for ep in EPOCHS:
            export_epoch(r["name"], region, months, ep)
        print(r["name"], "months", months, "exports started")
