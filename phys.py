"""TRM cell inputs, Shapley attribution, uniform-kB variants and the intrinsic biophysical mechanism (IBM)."""
import os, sys, json
import numpy as np, pandas as pd
from scipy import ndimage
import tempfile
from paths import PIPELINE
_tmp = tempfile.mkdtemp(prefix='suhi42_')
os.environ.setdefault('SUHI63_DATA', _tmp); os.environ.setdefault('SUHI63_OUT', _tmp)   # the shared pipeline needs these folders; nothing is written there here
import suhi63_config as C
import suhi63_03_trm_attribution as T

ORIG_KB = T.kb_inverse
CELL = 120.0


def set_uniform_kb(k):
    if k is None: T.kb_inverse = ORIG_KB
    else: T.kb_inverse = lambda ustar, z0m, fb, fv, fs, kb_veg=None, kb_build_scale=None: np.full(np.shape(z0m), float(k))


def emissivity(ndvi, isa):
    pv = np.clip((ndvi - 0.2) / 0.3, 0, 1) ** 2
    e = np.where(ndvi < 0.2, 0.97, np.where(ndvi > 0.5, 0.99, 0.004 * pv + 0.986))
    return isa * 0.95 + (1 - isa) * e


def load(path):
    d = dict(np.load(path, allow_pickle=True)); d['forcing'] = json.loads(str(d['forcing'])); return d


def masks(d):
    inside = d['inside'] & np.isfinite(d['lst']) & np.isfinite(d['isa']) & (np.nan_to_num(d['water']) < 0.5)
    sm = np.nan_to_num(d['smod'], nan=-1); bf = np.nan_to_num(d['ghs_s']) / 1e4
    centre = inside & (sm == 30)
    lab, n = ndimage.label(centre)                       # largest urban centre (the city's own)
    if n > 1:
        sizes = ndimage.sum(centre, lab, range(1, n + 1)); centre = lab == (1 + int(np.argmax(sizes)))
    rural = inside & np.isin(sm, [11, 12, 13])
    bg = rural & (bf < 0.02)
    sett = rural & (bf >= 0.10)
    near = ndimage.binary_dilation(sett, iterations=int(5000 / CELL)) & bg     # local references within 5 km
    return dict(land=inside, centre=centre, bg=bg, sett=sett, ref=near, bf=bf)


def cell_table(d, m):
    f = d['forcing']; sel = m['land']
    ta2 = f['2m_temperature']; td = f['2m_dewpoint_temperature']; ps = f['surface_pressure']
    u10 = float(np.hypot(f['10m_u_component_of_wind'], f['10m_v_component_of_wind']))
    ea = 611.2 * np.exp(17.67 * (td - 273.15) / (td - 29.65)); qa = 0.622 * ea / (ps - 0.378 * ea)
    elev = np.nan_to_num(d['elev'][sel], nan=float(d['orog']))
    ta = ta2 - 0.0065 * (elev - float(d['orog'])) - 0.0098 * (C.Z_REF - 2.0)       # to cell elevation and to z_ref
    ps_c = ps * np.exp(-(elev - float(d['orog'])) / 8400.0)
    lw = 1.24 * ((ea / 100) / ta2) ** (1 / 7) * C.SIGMA_SB * ta2 ** 4                      # Brutsaert
    isa = np.clip(d['isa'][sel], 0, 1); bf = np.clip(m['bf'][sel], 0, 1)
    vol = np.nan_to_num(d['ghs_v'][sel]) / 1e4 * CELL ** 2
    ch = d['canopy_h'][sel]; tree = np.clip(np.nan_to_num(d['tree'][sel]), 0, 1)
    dom = (tree >= 0.5) & np.isfinite(ch)
    th_city = float(np.nanmedian(ch[dom])) if dom.sum() > 20 else 10.0
    tree_h = np.where(dom, ch, th_city); tree_h = np.where(np.isfinite(tree_h), tree_h, th_city)
    ndvi = np.clip(np.nan_to_num(d['ndvi'][sel]), -1, 1)
    return pd.DataFrame(dict(lst=d['lst'][sel], ta=ta, qa=np.full(sel.sum(), qa), ps=ps_c, u10=np.full(sel.sum(), u10),
                             sw_in=np.full(sel.sum(), f['mean_surface_downward_short_wave_radiation_flux']), lw_in=np.full(sel.sum(), lw),
                             albedo=np.clip(np.nan_to_num(d['albedo'][sel], nan=0.15), 0.02, 0.6), ndvi=ndvi, emis=emissivity(ndvi, isa),
                             isa=isa, bf=bf, volume=vol, canopy=tree, tree_h=tree_h))


def cell_inputs(df, kb_uniform=None, storage=None):
    """As suhi63 cell_inputs, with GHSL building fraction/volume for roughness and kB weights and ISA for storage."""
    set_uniform_kb(kb_uniform)
    try:
        ta, qa, ps, ts = df.ta.values, df.qa.values, df.ps.values, df.lst.values
        isa, bf, canopy = df.isa.values, np.minimum(df.bf.values, df.isa.values + 1e-6), df.canopy.values
        f_veg = np.clip(canopy + np.clip(df.ndvi.values, 0, 1) * (1 - canopy - isa), 0, 1 - isa)
        f_soil = np.clip(1 - bf - f_veg, 0, 1)                         # paved ground counts as smooth ground
        zd, z0m, H = T.roughness(bf, df.volume.values, canopy, df.tree_h.values)
        atm = T.atmosphere(ta, qa, ps, df.emis.values)
        u = T.wind_at_ref(df.u10.values)
        ra = T.aerodynamic_resistance(u, zd, z0m, ts, ta, atm['rho'], bf, f_veg, f_soil)
        rn = T.net_radiation_apparent(df.sw_in.values, df.lw_in.values, df.albedo.values, df.emis.values, ta)
        g = T.ground_heat(rn, ts, df.albedo.values, df.ndvi.values, isa, storage)
        X = ts - ta
        rs, ra_eff = T.diagnose_rs(X, rn, g, ra, atm['lam0'], atm['rho'], atm['dq'], atm['sq'])
    finally:
        set_uniform_kb(None)
    return pd.DataFrame(dict(X=X, rn=rn, g=g, ra=ra, ra_adj=ra_eff - ra, rs=rs, **atm), index=df.index)


def ibm(A, B):
    """Intrinsic biophysical mechanism (Lee et al. 2011; Zhao et al. 2014) between reference A and urban B states,
    with r_a including the closure adjustment; terms evaluated at the mean state."""
    def parts(s):
        ra = s['ra'] + s['ra_adj']; H = s['rho'] * C.CP * s['X'] / ra
        LE = s['rn'] - s['g'] - s['X'] / s['lam0'] - H
        return ra, H, LE
    raA, HA, LEA = parts(A); raB, HB, LEB = parts(B)
    if LEA <= 0 or LEB <= 0: return dict(ibm_aero=np.nan, ibm_bowen=np.nan, ibm_rad=np.nan, ibm_g=np.nan, ibm_valid=False)
    bA, bB = HA / LEA, HB / LEB
    lam0 = 0.5 * (A['lam0'] + B['lam0']); rho = 0.5 * (A['rho'] + B['rho'])
    ra = 0.5 * (raA + raB); beta = 0.5 * (bA + bB); rn = 0.5 * (A['rn'] + B['rn']); g = 0.5 * (A['g'] + B['g'])
    f = rho * C.CP * lam0 / ra * (1 + 1 / beta)
    df1 = -rho * C.CP * lam0 / ra ** 2 * (1 + 1 / beta) * (raB - raA)
    df2 = -rho * C.CP * lam0 / ra / beta ** 2 * (bB - bA)
    k = -lam0 * (rn - g) / (1 + f) ** 2
    return dict(ibm_aero=k * df1, ibm_bowen=k * df2, ibm_rad=lam0 / (1 + f) * (B['rn'] - A['rn']),
                ibm_g=-lam0 / (1 + f) * (B['g'] - A['g']), ibm_valid=True, beta_ref=bA, beta_urb=bB)


def attribute(ci, ma, mb):
    A = T.aggregate_state(ci, ma); Bs = T.aggregate_state(ci, mb)
    phi = T.shapley(A, Bs)
    out = dict(aero=phi['ra'], imperv=phi['rs'], rad=phi['rn'], stor=phi['g'], clos=phi['ra_adj'], clim=phi['climate'],
               dX_obs=Bs['X'] - A['X'])
    out.update(ibm(A, Bs))
    return out


def analyze(path, variants=(('base', None), ('kB2', 2.0), ('kB7', 7.0))):
    d = load(path); m = masks(d)
    df = cell_table(d, m); lm = m['land'][m['land']]
    idx = {k: pd.Series(m[k][m['land']]) for k in ('centre', 'bg', 'sett', 'ref')}
    res = {'n_dates': int(d['n_dates']), 'n_centre': int(idx['centre'].sum()), 'n_bg': int(idx['bg'].sum()), 'n_sett': int(idx['sett'].sum())}
    for name, kb in variants:
        ci = cell_inputs(df, kb_uniform=kb)
        clos = ci.ra_adj > 1e-6
        res[f'{name}_clos_land'] = float(clos.mean())
        for k in ('centre', 'bg', 'sett'):
            res[f'{name}_clos_{k}'] = float(clos[idx[k].values].mean()) if idx[k].sum() else np.nan
        if idx['centre'].sum() >= 20 and idx['bg'].sum() >= 50:
            for kk, vv in attribute(ci, idx['bg'].values, idx['centre'].values).items(): res[f'{name}_suhi_{kk}'] = vv
        if idx['sett'].sum() >= 20 and idx['ref'].sum() >= 50:
            for kk, vv in attribute(ci, idx['ref'].values, idx['sett'].values).items(): res[f'{name}_rhi_{kk}'] = vv
    return res
