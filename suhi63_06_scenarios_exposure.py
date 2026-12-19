"""
SUHI_RHI_63 -- step 6: first-order scenarios and surface-temperature exposure.

Implements Methods "Levers, scenarios and exposure":
  S1  ten percentage points less ISA where ISA > 0.5, with the city's causal effect;
  S2  greener rings within the causal cooling distance, with the city's ring effects;
  S3  roof albedo +0.10, evaluated in the nonlinear TRM of every cell;
  S4  20 % lower r_a where the aerodynamic term warms, evaluated in the TRM;
S3 and S4 are evaluated separately and jointly (interaction = joint minus sum); S1 and S2 are added to
them on the (untested) assumption that they act independently of the radiative and aerodynamic pathways.
These are FIRST-ORDER scenarios. Exposure = residents (GHS-POP 2020 distributed to 120-m cells in
proportion to built-up surface) in cells whose c.2024 surface temperature exceeds the rural background
by >= 2 degC (also 1.5 and 3 degC). It is SURFACE-temperature exposure, not air-temperature exposure
or a health burden.
"""
import numpy as np
import pandas as pd

import suhi63_config as C
import suhi63_stats as S
from suhi63_03_trm_attribution import trm_X, shapley, aggregate_state, CLIMATE


def cell_trm(ci, rn=None, ra_scale=None):
    """TRM temperature of every cell, optionally with modified net radiation or r_a."""
    rn = ci["rn"].values if rn is None else rn
    ra = (ci["ra"] + ci["ra_adj"]).values * (1.0 if ra_scale is None else ra_scale)
    return trm_X(rn, ci["g"].values, ra, ci["rs"].values, ci["lam0"].values, ci["rho"].values,
                 ci["dq"].values, ci["sq"].values)


def aero_term_warms(ci, bg_state):
    """Cells whose aerodynamic Shapley term relative to the background aggregate state is positive."""
    flag = np.zeros(len(ci), bool)
    for n, (_, r) in enumerate(ci.iterrows()):
        st = {k: r[k] for k in ("X", "rn", "g", "ra", "ra_adj", "rs") + CLIMATE}
        flag[n] = shapley(bg_state, st)["ra"] > 0
    return flag


def scenarios(cells, ci, bg_state, theta_isa, ring_cooling=None, sw_in=None):
    """Cooling (degC, negative = cooler) of every cell under S1-S4, the joint S3+S4 and the package."""
    base = cell_trm(ci)
    isa = ci["isa"].values
    s1 = np.where(isa > C.S1_ISA_MIN, -theta_isa * (C.S1_ISA_DROP / 0.10), 0.0)   # theta per 10 pp
    s2 = np.zeros(len(ci)) if ring_cooling is None else np.asarray(ring_cooling, float)
    sw = cells["sw_in"].values if sw_in is None else sw_in
    rn3 = ci["rn"].values - C.S3_ROOF_ALBEDO * isa * sw                            # roofs ~ built-up fraction
    warm = aero_term_warms(ci, bg_state)
    scale = np.where(warm, C.S4_RA_FACTOR, 1.0)
    s3 = cell_trm(ci, rn=rn3) - base
    s4 = cell_trm(ci, ra_scale=scale) - base
    s34 = cell_trm(ci, rn=rn3, ra_scale=scale) - base
    return pd.DataFrame(dict(S1=s1, S2=s2, S3=s3, S4=s4, S34_joint=s34, S34_interaction=s34 - (s3 + s4),
                             package_joint=s1 + s2 + s34, package_additive=s1 + s2 + s3 + s4), index=ci.index)


def exposure(cell_hi, pop, cooling=None, thresholds=C.EXPOSURE_THRESHOLDS):
    """Residents in cells whose surface temperature exceeds the rural background by >= threshold,
    before and after the cooling; returns counts and the percentage reduction."""
    after = cell_hi + (0 if cooling is None else cooling)
    out = {}
    for t in thresholds:
        b = np.nansum(pop[cell_hi >= t]); a = np.nansum(pop[after >= t])
        out[t] = dict(before=b, after=a, reduction_pct=100 * (1 - a / b) if b > 0 else np.nan)
    return out


def population_to_cells(pop_1km_value, built):
    """Distribute GHS-POP counts to 120-m cells in proportion to built-up surface within the parent cell."""
    w = np.asarray(built, float); return pop_1km_value * w / w.sum() if w.sum() > 0 else pop_1km_value * 0


def albedo_offset(theta_isa, s3_cooling):
    """Roof-albedo increase that offsets ten points of new sealing: 0.10 theta_ISA / |S3|."""
    return 0.10 * theta_isa / abs(s3_cooling)


def summarize(city_tab, value, weight=None):
    """Population-weighted median over city-regions with a bootstrap interval."""
    if weight is None:
        return S.boot_ci(city_tab[value])
    rng = np.random.default_rng(C.SEED); v, w = city_tab[value].values, city_tab[weight].values
    est = S.weighted_median(v, w)
    b = [S.weighted_median(v[i], w[i]) for i in (rng.integers(0, len(v), len(v)) for _ in range(C.N_BOOT))]
    return est, np.percentile(b, 2.5), np.percentile(b, 97.5)
