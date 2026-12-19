"""Approximate-free rerun of the c. 2024 attribution for TC's two requests.
Inputs as in the Methods: Landsat C2 L2 (Planetary Computer), ERA5 (ARCO-ERA5, Google), GHSL R2023A (JRC),
ESA WorldCover 2021 and Copernicus DEM (Planetary Computer), ETH canopy height 2020 (ETH libdrive)."""
import os, re, io, time, json, zipfile, datetime as dt
import numpy as np, pandas as pd, requests
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
import pystac_client, planetary_computer
from concurrent.futures import ThreadPoolExecutor

from paths import RESULTS as ROOT, CACHE
os.makedirs(CACHE, exist_ok=True)
CELL = 120.0; RADIUS = 35000.0
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif,.TIF,.tiff',
                  GDAL_HTTP_MAX_RETRY='5', GDAL_HTTP_RETRY_DELAY='2', VSI_CACHE='TRUE', GDAL_HTTP_TIMEOUT='90', GDAL_HTTP_CONNECTTIMEOUT='30')
S = requests.Session()
ERA = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ETH_TOK = "cO8or7iOe5dT2Rt"
GHSL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL"


def get(u, tries=10, **k):
    last = None
    for i in range(tries):
        try:
            r = S.get(u, timeout=180, **k)
            if r.status_code in (200, 206): return r
            last = f'status {r.status_code}'
            if r.status_code == 404: break
        except Exception as e:
            last = str(e)[:120]
        time.sleep(min(30, 2 * (i + 1)))
    raise RuntimeError(f'{u}: {last}')


def catalog():
    return pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace)


# ------------------------------------------------------------------ grid
def grid(lat, lon, epsg):
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    n = int(np.ceil(2 * RADIUS / CELL))
    x0 = np.floor((x - RADIUS) / CELL) * CELL; y0 = np.ceil((y + RADIUS) / CELL) * CELL
    tr = from_origin(x0, y0, CELL, CELL)
    xs = x0 + (np.arange(n) + 0.5) * CELL; ys = y0 - (np.arange(n) + 0.5) * CELL
    X, Y = np.meshgrid(xs, ys)
    inside = (X - x) ** 2 + (Y - y) ** 2 <= RADIUS ** 2
    return dict(crs=f'EPSG:{epsg}', transform=tr, shape=(n, n), inside=inside, cx=x, cy=y)


def read_to_grid(src_path, g, resampling=Resampling.average, band=1, dtype='float32', nodata=None, env=None):
    with rasterio.Env(**(env or {})):
        with rasterio.open(src_path) as src:
            with WarpedVRT(src, crs=g['crs'], transform=g['transform'], width=g['shape'][1], height=g['shape'][0],
                           resampling=resampling, src_nodata=nodata if nodata is not None else src.nodata) as v:
                return v.read(band, out_dtype=dtype, masked=True).filled(np.nan) if dtype.startswith('float') else v.read(band)


# ------------------------------------------------------------------ Landsat composites
def warm_months(txt):
    M = {m: i for i, m in enumerate(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'], 1)}
    ms = re.findall(r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)', txt)
    if len(ms) >= 2:
        a, b = M[ms[0]], M[ms[-1]]
        out = [a]; m = a
        while m != b: m = m % 12 + 1; out.append(m)
        return out
    return [M[m] for m in ms]


def landsat_items(cat, lat, lon, months, years=(2022, 2025), max_cloud=90):
    d = 0.4
    items = cat.search(collections=['landsat-c2-l2'], bbox=[lon - d, lat - d, lon + d, lat + d],
                       datetime=f'{years[0]}-01-01/{years[1]}-12-31',
                       query={'eo:cloud_cover': {'lt': max_cloud}, 'platform': {'in': ['landsat-8', 'landsat-9']}}).item_collection()
    return [it for it in items if it.datetime.month in months]


QA_BAD = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)    # fill, dilated, cirrus, cloud, shadow, snow


def read_scene(it, g, min_clear=0.20):
    try:
        qa = read_to_grid(it.assets['qa_pixel'].href, g, Resampling.nearest, dtype='uint16')
        conf = (qa >> 8) & 3                                   # cloud confidence
        clear = ((qa & QA_BAD) == 0) & (conf < 2) & (qa != 1) & (qa != 0)
        frac = clear[g['inside']].mean()
        if frac < min_clear: return None
        out = {'clear': clear, 'frac': frac, 'dt': it.datetime}
        st = read_to_grid(it.assets['lwir11'].href, g, Resampling.average, nodata=0)
        out['lst'] = np.where(clear, st * 0.00341802 + 149.0, np.nan)
        for b in ('blue', 'red', 'nir08', 'swir16', 'swir22'):
            v = read_to_grid(it.assets[b].href, g, Resampling.average, nodata=0) * 2.75e-5 - 0.2
            out[b] = np.where(clear, v, np.nan)
        return out
    except Exception as e:
        print('scene fail', it.id, str(e)[:80]); return None


def composite(items, g, nmax=40, workers=8):
    items = sorted(items, key=lambda i: i.properties['eo:cloud_cover'])[:nmax]
    with ThreadPoolExecutor(workers) as ex:
        sc = [s for s in ex.map(lambda i: read_scene(i, g), items) if s is not None]
    if len(sc) < 3:                                       # persistently cloudy warm season: accept partly clear scenes
        with ThreadPoolExecutor(workers) as ex:
            sc = [s for s in ex.map(lambda i: read_scene(i, g, 0.05), items) if s is not None]
    # drop anomalous dates: scene median LST over clear inside cells far below the rest (cold outliers)
    med = np.array([np.nanmedian(s['lst'][g['inside']]) for s in sc])
    keep = med > np.nanmedian(med) - 2.5 * 1.4826 * np.nanmedian(np.abs(med - np.nanmedian(med)))
    sc = [s for s, k in zip(sc, keep) if k]
    with np.errstate(all='ignore'):
        comp = {k: np.nanmedian(np.stack([s[k] for s in sc]), 0) for k in ('lst', 'blue', 'red', 'nir08', 'swir16', 'swir22')}
    comp['n_dates'] = len(sc); comp['dates'] = [s['dt'] for s in sc]
    comp['ndvi'] = (comp['nir08'] - comp['red']) / (comp['nir08'] + comp['red'])
    comp['albedo'] = 0.356 * comp['blue'] + 0.130 * comp['red'] + 0.373 * comp['nir08'] + 0.085 * comp['swir16'] + 0.072 * comp['swir22'] - 0.0018
    return comp


# ------------------------------------------------------------------ ERA5 at overpass
_meta = None
def era_meta():
    global _meta
    if _meta is None: _meta = get(ERA + '/.zmetadata').json()['metadata']
    return _meta


def era_field(var, idx):
    import numcodecs
    a = era_meta()[f'{var}/.zarray']
    raw = get(f'{ERA}/{var}/{idx}.0.0').content
    arr = np.frombuffer(numcodecs.Blosc().decode(raw), dtype=a['dtype']).reshape(a['chunks'][1:])
    return arr


def era_point(arr, lat, lon):
    la = (90 - lat) / 0.25; lo = (lon % 360) / 0.25
    i0, j0 = int(np.floor(la)), int(np.floor(lo)); fi, fj = la - i0, lo - j0
    j1 = (j0 + 1) % 1440
    return ((1 - fi) * (1 - fj) * arr[i0, j0] + (1 - fi) * fj * arr[i0, j1] + fi * (1 - fj) * arr[i0 + 1, j0] + fi * fj * arr[i0 + 1, j1])


ERA_VARS = ['2m_temperature', '2m_dewpoint_temperature', 'surface_pressure', '10m_u_component_of_wind',
            '10m_v_component_of_wind', 'mean_surface_downward_short_wave_radiation_flux']


def era_forcing(dates, lat, lon, workers=12):
    """Values at the overpass, interpolated linearly in time between the two bracketing hours."""
    t0 = dt.datetime(1940, 1, 1, tzinfo=dt.timezone.utc)
    jobs = []
    for d in dates:
        h = (d - t0).total_seconds() / 3600.0
        i0 = int(np.floor(h)); w = h - i0
        for v in ERA_VARS:
            jobs += [(v, i0), (v, i0 + 1)]
    jobs = sorted(set(jobs))
    with ThreadPoolExecutor(workers) as ex:
        vals = dict(zip(jobs, ex.map(lambda j: float(era_point(era_field(*j), lat, lon)), jobs)))
    rows = []
    for d in dates:
        h = (d - t0).total_seconds() / 3600.0; i0 = int(np.floor(h)); w = h - i0
        r = {v: (1 - w) * vals[(v, i0)] + w * vals[(v, i0 + 1)] for v in ERA_VARS}
        # the flux is the mean over the hour ending at the time stamp: take the hour containing the overpass
        r['mean_surface_downward_short_wave_radiation_flux'] = vals[('mean_surface_downward_short_wave_radiation_flux', i0 + 1)]
        r['date'] = d; rows.append(r)
    return pd.DataFrame(rows)


def era_orography(lat, lon):
    a = era_meta()['geopotential_at_surface/.zarray']
    import numcodecs
    idx = int((dt.datetime(2020, 1, 1) - dt.datetime(1940, 1, 1)).total_seconds() // 3600)
    arr = era_field('geopotential_at_surface', idx)
    return float(era_point(arr, lat, lon)) / 9.80665


# ------------------------------------------------------------------ GHSL (Mollweide tiles)
GH = {
 'S': ('GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100/V1-0/tiles', 'GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0', 1e5),
 'V': ('GHS_BUILT_V_GLOBE_R2023A/GHS_BUILT_V_E2020_GLOBE_R2023A_54009_100/V1-0/tiles', 'GHS_BUILT_V_E2020_GLOBE_R2023A_54009_100_V1_0', 1e5),
 'H': ('GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles', 'GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100_V1_0', 1e5),
 'SMOD': ('GHS_SMOD_GLOBE_R2023A/GHS_SMOD_E2020_GLOBE_R2023A_54009_1000/V2-0/tiles', 'GHS_SMOD_E2020_GLOBE_R2023A_54009_1000_V2_0', 1e6),
}


def ghsl_tiles(g):
    from pyproj import Transformer
    t = Transformer.from_crs(g['crs'], 'ESRI:54009', always_xy=True)
    x0, y0 = g['transform'].c, g['transform'].f; n = g['shape'][0] * CELL
    xs, ys = np.meshgrid(np.linspace(x0, x0 + n, 9), np.linspace(y0 - n, y0, 9))
    mx, my = t.transform(xs.ravel(), ys.ravel())
    tiles = set()
    for a, b in zip(mx, my):
        tiles.add((int((9000000 - b) // 1e6) + 1, int((a + 18041000) // 1e6) + 1))
    return sorted(tiles)


def ghsl_file(prod, r, c):
    folder, stem, _ = GH[prod]
    path = os.path.join(CACHE, f'{stem}_R{r}_C{c}.tif')
    if os.path.exists(path): return path
    try:
        b = get(f'{GHSL}/{folder}/{stem}_R{r}_C{c}.zip').content
    except RuntimeError as e:
        if '404' in str(e): return None
        raise
    z = zipfile.ZipFile(io.BytesIO(b)); tif = [n for n in z.namelist() if n.endswith('.tif')][0]
    with open(path, 'wb') as f: f.write(z.read(tif))
    return path


def ghsl_grid(prod, g, resampling):
    out = np.full(g['shape'], np.nan, 'float32')
    for r, c in ghsl_tiles(g):
        p = ghsl_file(prod, r, c)
        if p is None: continue
        with rasterio.open(p) as src:
            nod = src.nodata
        a = read_to_grid(p, g, resampling, nodata=nod)
        out = np.where(np.isnan(out), a, out)
    return out


# ------------------------------------------------------------------ WorldCover, DEM, canopy height
WC = {'built': [50], 'tree': [10, 95], 'water': [80], 'bare': [60, 70], 'low': [20, 30, 40, 90, 100]}


def worldcover(cat, g, lat, lon):
    from rasterio.windows import from_bounds
    d = 0.45
    items = cat.search(collections=['esa-worldcover'], bbox=[lon - d, lat - d, lon + d, lat + d],
                       query={'esa_worldcover:product_version': {'eq': '2.0.0'}}).item_collection()
    acc = {k: np.zeros(g['shape'], 'float32') for k in WC}; wsum = np.zeros(g['shape'], 'float32')
    for it in items:
        with rasterio.open(it.assets['map'].href) as src:
            win = from_bounds(lon - d, lat - d, lon + d, lat + d, src.transform).round_offsets().round_lengths()
            try:
                win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            except rasterio.errors.WindowError:
                continue
            a = src.read(1, window=win); tr = src.window_transform(win); crs = src.crs
        valid = (a > 0).astype('float32')
        dv = np.zeros(g['shape'], 'float32')
        reproject(valid, dv, src_transform=tr, src_crs=crs, dst_transform=g['transform'], dst_crs=g['crs'], resampling=Resampling.average)
        for k, cls in WC.items():
            ind = np.isin(a, cls).astype('float32'); dst = np.zeros(g['shape'], 'float32')
            reproject(ind, dst, src_transform=tr, src_crs=crs, dst_transform=g['transform'], dst_crs=g['crs'], resampling=Resampling.average)
            acc[k] += dst * dv
        wsum += dv
    return {k: np.where(wsum > 0, v / np.maximum(wsum, 1e-6), np.nan) for k, v in acc.items()}


def dem(cat, g, lat, lon):
    d = 0.45
    items = cat.search(collections=['cop-dem-glo-30'], bbox=[lon - d, lat - d, lon + d, lat + d]).item_collection()
    out = np.full(g['shape'], np.nan, 'float32')
    for it in items:
        a = read_to_grid(it.assets['data'].href, g, Resampling.average)
        out = np.where(np.isnan(out), a, out)
    return out


def canopy_height(g, lat, lon):
    d = 0.45; out = np.full(g['shape'], np.nan, 'float32')
    tiles = set()
    for la in (lat - d, lat + d):
        for lo in (lon - d, lon + d):
            tl = int(np.floor(la / 3) * 3); tg = int(np.floor(lo / 3) * 3)
            tiles.add(f"{'N' if tl >= 0 else 'S'}{abs(tl):02d}{'E' if tg >= 0 else 'W'}{abs(tg):03d}")
    env = dict(GDAL_HTTP_USERPWD=f'{ETH_TOK}:', GDAL_HTTP_AUTH='BASIC')
    for t in sorted(tiles):
        p = f'/vsicurl/https://libdrive.ethz.ch/public.php/webdav/3deg_cogs/ETH_GlobalCanopyHeight_10m_2020_{t}_Map.tif'
        try:
            a = read_to_grid(p, g, Resampling.average, nodata=255, env=env)
        except Exception as e:
            print('canopy tile', t, str(e)[:80]); continue
        out = np.where(np.isnan(out), a, out)
    return out


# ------------------------------------------------------------------ assemble one city-region
def build_city(name, lat, lon, epsg, months, cat=None, stage='all'):
    """stage 'base': everything except GHSL (saved as city_<name>_base.npz); 'ghsl' adds GHSL; 'all' both."""
    out = os.path.join(CACHE, f'city_{name}.npz'); base = os.path.join(CACHE, f'city_{name}_base.npz')
    if os.path.exists(out): return out
    g = grid(lat, lon, epsg)
    if not os.path.exists(base):
        cat = cat or catalog()
        items = landsat_items(cat, lat, lon, months)
        try:
            comp = composite(items, g)
        except ValueError:                                  # only partial-overlap scenes among the least cloudy
            from shapely.geometry import shape, Point
            items = [i for i in items if shape(i.geometry).contains(Point(lon, lat))]
            comp = composite(items, g)
        forc = era_forcing(comp['dates'], lat, lon)
        orog = era_orography(lat, lon)
        wc = worldcover(cat, g, lat, lon)
        z = dem(cat, g, lat, lon)
        ch = canopy_height(g, lat, lon)
        np.savez_compressed(base, inside=g['inside'], lst=comp['lst'], albedo=comp['albedo'], ndvi=comp['ndvi'],
                            isa=wc['built'], tree=wc['tree'], water=wc['water'], bare=wc['bare'], low=wc['low'], elev=z,
                            canopy_h=ch, orog=orog, n_dates=comp['n_dates'],
                            forcing=forc.drop(columns='date').median().to_json(), dates=json.dumps([str(d) for d in comp['dates']]))
    if stage == 'base': return base
    d = dict(np.load(base, allow_pickle=True))
    d['ghs_s'] = ghsl_grid('S', g, Resampling.average); d['ghs_v'] = ghsl_grid('V', g, Resampling.average)
    d['ghs_h'] = ghsl_grid('H', g, Resampling.average); d['smod'] = ghsl_grid('SMOD', g, Resampling.nearest)
    np.savez_compressed(out, **d)
    return out
