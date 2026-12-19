"""
SUHI_RHI_63 -- step 3: roughness, two-resistance model (TRM) and Shapley attribution.

Implements Methods "Roughness, resistance and energy balance" and "Attribution of heat islands
and of their change" (equations 4-8):
  * Macdonald et al. (1998) morphometric roughness of buildings and trees (eq. 4), heat roughness
    from Kanda et al. (2007) for buildings and Brutsaert for bare soil, kB-1 for vegetation;
  * aerodynamic resistance at the reference height with Monin-Obukhov stability (eq. 5);
  * apparent net radiation, Bastiaanssen ground heat flux with an impervious storage fraction;
  * the TRM surface-air temperature difference X (eq. 6), the diagnosed surface resistance r_s and
    the closure adjustment of r_a where no evaporation is possible;
  * exact Shapley values over six players (eq. 7), the pairwise Shapley interaction index (eq. 8),
    the 16-combination split of the aerodynamic player and the impervious share
    s = phi_s / (phi_a + phi_s).
"""
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import suhi63_config as C

NU = 1.5e-5            # kinematic viscosity of air (m2 s-1)
RD = 287.05


# ======================================================================= roughness (eq. 4)
def macdonald(H, lam_p, lam_f, A=C.MAC_A, beta=C.MAC_BETA, cd=C.MAC_CD):
    """Displacement height and momentum roughness length (Macdonald et al. 1998)."""
    H = np.maximum(H, 0.1); lam_p = np.clip(lam_p, 1e-4, 0.95)
    zd = H * (1 + A ** (-lam_p) * (lam_p - 1))
    z0 = H * (1 - zd / H) * np.exp(-(0.5 * beta * cd / C.KAPPA ** 2 * (1 - zd / H) * np.maximum(lam_f, 1e-4)) ** -0.5)
    return zd, z0


def roughness(built, volume, canopy, tree_h, bare_z0=0.01, veg_low_z0=0.05):
    """Combined building and tree roughness of a 120-m cell.
    built: GHSL built-up fraction; volume: built-up volume (m3) per cell; canopy: tree cover
    fraction; tree_h: canopy height (m). Trees enter with frontal area reduced by porosity."""
    area = C.CELL_M ** 2
    hb = np.where(built > 0, volume / np.maximum(built * area, 1.0), 0.0)
    ht = np.where(canopy > 0, tree_h, 0.0)
    lp_b, lp_t = np.asarray(built, float), np.asarray(canopy, float) * 1.0
    lf_b = lp_b * hb / C.BUILDING_LENGTH_M
    lf_t = lp_t * ht / 10.0 * (1 - C.TREE_POROSITY)            # 10-m crown width
    lam_p = lp_b + lp_t * (1 - C.TREE_POROSITY)
    lam_f = lf_b + lf_t
    H = np.where(lam_p > 0, (lp_b * hb + lp_t * (1 - C.TREE_POROSITY) * ht) / np.maximum(lam_p, 1e-6), 0.0)
    zd, z0 = macdonald(H, lam_p, lam_f)
    obstacle = (H > 1.0) & (lam_p > 0.01)
    # cells without buildings or trees take class roughness lengths
    z0 = np.where(obstacle, z0, np.where(canopy > 0.05, veg_low_z0, bare_z0))
    zd = np.where(obstacle, zd, 0.0)
    return zd, z0, H


def kb_inverse(ustar, z0m, f_build, f_veg, f_soil, kb_veg=None, kb_build_scale=None):
    """Excess resistance kB-1: Kanda et al. (2007) for buildings, Brutsaert (1982) for bare soil,
    a constant for vegetation; area-weighted."""
    kb_veg = C.KB_VEG if kb_veg is None else kb_veg
    kb_build_scale = C.KB_BUILDING_SCALE if kb_build_scale is None else kb_build_scale
    re_star = np.maximum(ustar * z0m / NU, 1e-3)
    kb_b = kb_build_scale * (1.29 * re_star ** 0.25 - 2.0)
    kb_s = 2.46 * re_star ** 0.25 - np.log(7.4)
    tot = np.maximum(f_build + f_veg + f_soil, 1e-6)
    return (f_build * kb_b + f_veg * kb_veg + f_soil * kb_s) / tot


# ======================================================================= aerodynamic resistance (eq. 5)
def _psi(zeta):
    """Businger-Dyer (Paulson) stability functions for momentum and heat."""
    zeta = np.asarray(zeta, float)
    x = (1 - 16 * np.minimum(zeta, 0)) ** 0.25
    psi_m_u = 2 * np.log((1 + x) / 2) + np.log((1 + x ** 2) / 2) - 2 * np.arctan(x) + np.pi / 2
    psi_h_u = 2 * np.log((1 + x ** 2) / 2)
    psi_s = -5 * np.minimum(np.maximum(zeta, 0), 1.0)
    return np.where(zeta < 0, psi_m_u, psi_s), np.where(zeta < 0, psi_h_u, psi_s)


def aerodynamic_resistance(u_ref, zd, z0m, ts, ta, rho, f_build, f_veg, f_soil,
                           z_ref=None, n_iter=8, kb_veg=None, kb_build_scale=None, return_parts=False):
    """r_a (s m-1) at the reference height with Monin-Obukhov stability, iterated on u* and L."""
    z_ref = C.Z_REF if z_ref is None else z_ref
    zr = np.maximum(z_ref - zd, 2 * z0m + 1.0)
    u = np.maximum(u_ref, 0.5)
    psim = psih = np.zeros_like(np.asarray(u, float))
    for _ in range(n_iter):
        ustar = C.KAPPA * u / np.maximum(np.log(zr / z0m) - psim, 0.5)
        kb = kb_inverse(ustar, z0m, f_build, f_veg, f_soil, kb_veg, kb_build_scale)
        z0h = z0m * np.exp(-kb)
        ra = (np.log(zr / z0m) - psim) * (np.log(zr / z0h) - psih) / (C.KAPPA ** 2 * u)
        H = rho * C.CP * (ts - ta) / np.maximum(ra, 1.0)
        L = -rho * C.CP * ta * ustar ** 3 / (C.KAPPA * C.G0 * np.where(np.abs(H) < 1e-3, 1e-3, H))
        psim, psih = _psi(zr / L)
    ra = np.clip(ra, 1.0, 1000.0)
    return (ra, ustar, z0h) if return_parts else ra


def wind_at_ref(u10, z0_bg=0.05, z_ref=None):
    """Log-law extrapolation of 10-m reanalysis wind to the reference height over the background."""
    z_ref = C.Z_REF if z_ref is None else z_ref
    return C.WIND_SCALE * u10 * np.log(z_ref / z0_bg) / np.log(10 / z0_bg)


# ======================================================================= energy balance and TRM (eq. 6)
def qsat(t, p):
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    return 0.622 * es / (p - 0.378 * es)


def atmosphere(ta, qa, ps, emis=0.97):
    """Atmospheric context of the TRM: lambda0, rho, humidity deficit and slope of saturation humidity."""
    rho = ps / (RD * ta * (1 + 0.61 * qa))
    lam0 = 1.0 / (4 * emis * C.SIGMA_SB * ta ** 3)
    dq = np.maximum(qsat(ta, ps) - qa, 0.0)
    sq = (qsat(ta + 0.05, ps) - qsat(ta - 0.05, ps)) / 0.1
    return dict(lam0=lam0, rho=rho, dq=dq, sq=sq)


def net_radiation_apparent(sw_in, lw_in, albedo, emis, ta):
    """Apparent net radiation: absorbed shortwave plus longwave with the surface at air temperature."""
    return (1 - albedo) * sw_in + emis * lw_in - emis * C.SIGMA_SB * ta ** 4


def ground_heat(rn, ts, albedo, ndvi, isa, storage=None):
    """Bastiaanssen (2000) G/Rn for the pervious part and a fixed storage fraction for impervious surfaces."""
    storage = C.IMPERVIOUS_STORAGE if storage is None else storage
    g_perv = (ts - 273.15) * (0.0038 + 0.0074 * albedo) * (1 - 0.98 * np.clip(ndvi, 0, 1) ** 4)
    return rn * ((1 - isa) * np.clip(g_perv, 0, 0.5) + isa * storage)


def trm_X(rn, g, ra, rs, lam0, rho, dq, sq):
    """Equation 6: surface-air temperature difference of the two-resistance model."""
    R = ra + rs
    f = rho * C.CP * lam0 / ra + rho * C.LV * sq * lam0 / R
    return lam0 * (rn - g - rho * C.LV * dq / R) / (1 + f)


def diagnose_rs(X, rn, g, ra, lam0, rho, dq, sq):
    """Invert eq. 6 for r_s. Where no evaporation is possible with the modelled r_a, r_s is set to its
    upper bound and r_a is raised to close the balance. Returns (rs, ra_effective)."""
    X, rn, g, ra, lam0, rho, dq, sq = np.broadcast_arrays(*map(np.atleast_1d, (X, rn, g, ra, lam0, rho, dq, sq)))
    num = rho * C.LV * lam0 * (X * sq + dq)
    den = lam0 * (rn - g) - X * (1 + rho * C.CP * lam0 / ra)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(den > 0, num / den, np.inf)
    rs = R - ra
    ra_eff = ra.astype(float).copy()
    fix = ~np.isfinite(rs) | (rs > C.RS_MAX)
    rs = np.clip(np.where(np.isfinite(rs), rs, C.RS_MAX), C.RS_MIN, C.RS_MAX)
    for i in np.where(fix)[0]:
        f = lambda r: trm_X(rn[i], g[i], r, C.RS_MAX, lam0[i], rho[i], dq[i], sq[i]) - X[i]
        try:
            ra_eff[i] = brentq(f, ra[i], 5000.0) if f(ra[i]) < 0 < f(5000.0) else ra[i]
        except ValueError:
            ra_eff[i] = ra[i]
    return rs, ra_eff


# ======================================================================= cell inputs
def cell_inputs(df, params=None):
    """All TRM inputs for every cell of an epoch table (columns as exported by step 1).
    params: optional overrides from config.ALT_TRM."""
    p = dict(KB_VEG=C.KB_VEG, KB_BUILDING_SCALE=C.KB_BUILDING_SCALE, Z_REF=C.Z_REF,
             IMPERVIOUS_STORAGE=C.IMPERVIOUS_STORAGE, WIND_SCALE=C.WIND_SCALE)
    p.update(params or {})
    ta, qa, ps = df["ta"].values, df["qa"].values, df["ps"].values
    ts = df["lst"].values
    isa = np.clip(df["built"].values, 0, 1); canopy = np.clip(df["canopy"].values, 0, 1)
    f_veg = np.clip(canopy + np.clip(df["ndvi"].values, 0, 1) * (1 - canopy - isa), 0, 1 - isa)
    f_soil = np.clip(1 - isa - f_veg, 0, 1)
    zd, z0m, H = roughness(isa, df["volume"].values, canopy, df["tree_h"].values)
    atm = atmosphere(ta, qa, ps, df["emis"].values)
    u = p["WIND_SCALE"] / C.WIND_SCALE * wind_at_ref(df["u10"].values, z_ref=p["Z_REF"])
    ra = aerodynamic_resistance(u, zd, z0m, ts, ta, atm["rho"], isa, f_veg, f_soil,
                                z_ref=p["Z_REF"], kb_veg=p["KB_VEG"], kb_build_scale=p["KB_BUILDING_SCALE"])
    rn = net_radiation_apparent(df["sw_in"].values, df["lw_in"].values, df["albedo"].values, df["emis"].values, ta)
    g = ground_heat(rn, ts, df["albedo"].values, df["ndvi"].values, isa, p["IMPERVIOUS_STORAGE"])
    X = ts - ta
    rs, ra_eff = diagnose_rs(X, rn, g, ra, atm["lam0"], atm["rho"], atm["dq"], atm["sq"])
    out = pd.DataFrame(dict(X=X, rn=rn, g=g, ra=ra, ra_adj=ra_eff - ra, rs=rs, isa=isa, f_veg=f_veg, f_soil=f_soil,
                            zd=zd, z0m=z0m, ln_z0m=np.log(z0m), H=H, u_ref=u, ts=ts, ta=ta, **atm), index=df.index)
    return out


# ======================================================================= aggregate states
PLAYERS = ("rn", "g", "ra", "ra_adj", "rs", "climate")
CLIMATE = ("lam0", "rho", "dq", "sq")


def aggregate_state(ci, mask):
    """Aggregate TRM state of a set of cells: means of fluxes and climate, resistances through
    conductances; r_s re-diagnosed from the mean observed X (bounded, hence a possible residual)."""
    c = ci.loc[mask]
    st = {k: c[k].mean() for k in ("X", "rn", "g") + CLIMATE}
    st["ra"] = 1 / np.mean(1 / c["ra"])
    ra_eff = 1 / np.mean(1 / (c["ra"] + c["ra_adj"]))
    st["ra_adj"] = ra_eff - st["ra"]
    rs, _ = diagnose_rs(st["X"], st["rn"], st["g"], ra_eff, st["lam0"], st["rho"], st["dq"], st["sq"])
    st["rs"] = float(rs[0])
    return st


def X_of(state):
    return float(trm_X(state["rn"], state["g"], state["ra"] + state["ra_adj"], state["rs"],
                       state["lam0"], state["rho"], state["dq"], state["sq"]))


# ======================================================================= Shapley (eqs. 7-8)
def _mix(A, B, S, players):
    st = dict(A)
    for k in S:
        if k == "climate":
            for c in CLIMATE:
                st[c] = B[c]
        else:
            st[k] = B[k]
    return st


def shapley(A, B, players=PLAYERS, value=X_of):
    """Exact Shapley values of the change value(B) - value(A); they sum to it without remainder."""
    n = len(players); cache = {}

    def v(S):
        key = frozenset(S)
        if key not in cache:
            cache[key] = value(_mix(A, B, S, players)) - value(A)
        return cache[key]
    phi = {}
    for k in players:
        rest = [p for p in players if p != k]; tot = 0.0
        for r in range(n):
            w = factorial(r) * factorial(n - r - 1) / factorial(n)
            for S in combinations(rest, r):
                tot += w * (v(S + (k,)) - v(S))
        phi[k] = tot
    return phi


def shapley_interaction(A, B, i, j, players=PLAYERS, value=X_of):
    """Pairwise Shapley interaction index I_ij (eq. 8)."""
    n = len(players); rest = [p for p in players if p not in (i, j)]
    v = lambda S: value(_mix(A, B, S, players)) - value(A)
    tot = 0.0
    for r in range(n - 1):
        w = factorial(r) * factorial(n - r - 2) / factorial(n - 1)
        for S in combinations(rest, r):
            tot += w * (v(S + (i, j)) - v(S + (i,)) - v(S + (j,)) + v(S))
    return tot


def _merge_adj(st):
    st = dict(st); st["ra"] = st["ra"] + st["ra_adj"]; st["ra_adj"] = 0.0; return st


def attribute_change(ci_early, ci_late, core_mask, ref_mask_early, ref_mask_late, closure="separate"):
    """Change of SUHI (or RHI) between two epochs for fixed cells: core attribution minus reference
    attribution, per player, with observed and modelled change, residual and the aero x surface interaction.
    closure: 'separate' (six players, reference), 'effective' (modelled and adjusted r_a as one player)
    or 'no_adjustment' (only cells whose r_a needed no closure adjustment)."""
    if closure == "no_adjustment":
        core_mask = np.asarray(core_mask) & (ci_early["ra_adj"].values == 0) & (ci_late["ra_adj"].values == 0)
        ref_mask_early = np.asarray(ref_mask_early) & (ci_early["ra_adj"].values == 0)
        ref_mask_late = np.asarray(ref_mask_late) & (ci_late["ra_adj"].values == 0)
    Ac, Bc = aggregate_state(ci_early, core_mask), aggregate_state(ci_late, core_mask)
    Ar, Br = aggregate_state(ci_early, ref_mask_early), aggregate_state(ci_late, ref_mask_late)
    players = PLAYERS
    if closure == "effective":
        Ac, Bc, Ar, Br = map(_merge_adj, (Ac, Bc, Ar, Br)); players = tuple(p for p in PLAYERS if p != "ra_adj")
    pc, pr = shapley(Ac, Bc, players), shapley(Ar, Br, players)
    res = {k: pc[k] - pr[k] for k in players}
    if closure == "effective":
        res["ra_adj"] = 0.0
    res["observed"] = (Bc["X"] - Br["X"]) - (Ac["X"] - Ar["X"])
    res["modelled"] = (X_of(Bc) - X_of(Br)) - (X_of(Ac) - X_of(Ar))
    res["residual"] = res["observed"] - res["modelled"]
    res["interaction_aero_surface"] = (shapley_interaction(Ac, Bc, "ra", "rs", players) - shapley_interaction(Ar, Br, "ra", "rs", players))
    return res


# ---------------------------------------------------------------- 16-combination split of r_a
RA_PARTS = ("momentum", "regime", "wind", "stability")


def ra_from_parts(cells_A, cells_B, take_B):
    """Aggregate modelled r_a when each of the four inputs is taken from epoch B (if in take_B) or A."""
    src = {k: (cells_B if k in take_B else cells_A) for k in RA_PARTS}
    m, rg, w, s = src["momentum"], src["regime"], src["wind"], src["stability"]
    ra = aerodynamic_resistance(w["u_ref"].values, m["zd"].values, np.exp(m["ln_z0m"].values), s["ts"].values,
                                s["ta"].values, s["rho"].values, rg["isa"].values, rg["f_veg"].values, rg["f_soil"].values)
    return 1 / np.mean(1 / ra)


def split_aerodynamic(ci_early, ci_late, mask):
    """Shapley split of the aerodynamic player into momentum roughness, heat-transfer regime,
    wind and stability (all 16 combinations), evaluated in the full TRM."""
    A, B = aggregate_state(ci_early, mask), aggregate_state(ci_late, mask)
    cA, cB = ci_early.loc[mask], ci_late.loc[mask]
    players = RA_PARTS + tuple(p for p in PLAYERS if p != "ra")

    def value(st):
        st = dict(st); st["ra"] = ra_from_parts(cA, cB, st.get("_take", ()))
        return X_of(st)

    def mix_value(S):
        st = _mix(A, B, [p for p in S if p not in RA_PARTS], PLAYERS)
        st["_take"] = tuple(p for p in S if p in RA_PARTS)
        return value(st)
    base = mix_value(())
    n = len(players); phi = {}
    cache = {}
    vv = lambda S: cache.setdefault(frozenset(S), mix_value(S) - base)
    for k in players:
        rest = [p for p in players if p != k]; tot = 0.0
        for r in range(n):
            w = factorial(r) * factorial(n - r - 1) / factorial(n)
            for S in combinations(rest, r):
                tot += w * (vv(S + (k,)) - vv(S))
        phi[k] = tot
    return phi


# ---------------------------------------------------------------- shares
def impervious_share(table, group_col=None, aero="ra", surf="rs", exclude_zone="Arid"):
    """s = phi_s / (phi_a + phi_s) from additive means over city-regions (Methods)."""
    t = table.copy()
    if group_col is None:
        g = {"All": t}
    else:
        g = {k: v for k, v in t.groupby(group_col) if k != exclude_zone}
        g["All"] = t
    rows = []
    for k, v in g.items():
        a, s = v[aero].mean(), v[surf].mean()
        rows.append(dict(group=k, n=len(v), aero=a, surface=s, share=s / (a + s) if (a + s) > 0 else np.nan))
    return pd.DataFrame(rows)


def leading_lever(ci, bg_state):
    """Largest positive TRM term of every cell relative to the background aggregate state:
    ventilation (r_a), de-sealing (r_s) or cool materials (net radiation)."""
    lever = []
    for i, r in ci.iterrows():
        st = {k: r[k] for k in ("X", "rn", "g", "ra", "ra_adj", "rs") + CLIMATE}
        phi = shapley(bg_state, st, players=("rn", "g", "ra", "ra_adj", "rs", "climate"))
        cand = {"ventilation": phi["ra"], "de-sealing": phi["rs"], "cool materials": phi["rn"]}
        k = max(cand, key=cand.get)
        lever.append(k if cand[k] > 0 else "none")
    return pd.Series(lever, index=ci.index)
