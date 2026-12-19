"""
SUHI_RHI_63 -- self-test on SYNTHETIC data.

Checks the code, not the study: (1) the TRM inversion reproduces the observed temperature,
(2) Shapley values add up exactly to the modelled change, (3) double machine learning recovers a known
effect, (4) Pettitt/PELT find a known break, and (5) steps 2-6 run end to end on three synthetic
city-regions. NONE of the numbers printed here are results of the study.

Run:  python suhi63_selftest.py
"""
import os, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

TMP = Path(tempfile.mkdtemp(prefix="suhi63_selftest_"))
os.environ["SUHI63_DATA"] = str(TMP / "data"); os.environ["SUHI63_OUT"] = str(TMP / "results")

import suhi63_config as C
import suhi63_stats as S
import suhi63_03_trm_attribution as T
import suhi63_04_causal_ml as CM

rng = np.random.default_rng(C.SEED)


def synthetic_city(name, zone, n=50, growth=(0.6, 0.8, 0.9, 1.0), sealing_gain=1.0):
    """A square city-region of n x n 120-m cells whose core grows over the four epochs; surface
    temperature is generated with the TRM itself so that the inversion can be checked."""
    (C.DATA / name).mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:n, 0:n]; r = np.hypot(xx - n / 2, yy - n / 2) * C.CELL_M
    lon0, lat0 = 10 + rng.random(), 45 + rng.random()
    villages = [(rng.integers(5, n - 5), rng.integers(5, n - 5)) for _ in range(6)]
    for k, ep in enumerate(C.EPOCHS):
        R = 1800 * growth[k]
        built = np.clip(0.9 * np.exp(-(r / R) ** 2) + rng.normal(0, 0.02, r.shape), 0, 1)
        for vy, vx in villages:
            built += 0.3 * np.exp(-((xx - vx) ** 2 + (yy - vy) ** 2) / 2.0) * growth[k]
        built = np.clip(built, 0, 1)
        canopy = np.clip(0.4 * (1 - built) + rng.normal(0, 0.05, r.shape), 0, 1)
        ndvi = np.clip(0.75 * (1 - built) + rng.normal(0, 0.03, r.shape), 0, 1)
        smod = np.where(built > 0.5, 30, np.where(built > 0.25, 21, 11))
        df = pd.DataFrame(dict(
            longitude=lon0 + xx.ravel() * C.CELL_M / 111320 / np.cos(np.radians(lat0)),
            latitude=lat0 + yy.ravel() * C.CELL_M / 110540,
            z=50 + 0.01 * xx.ravel() * C.CELL_M + rng.normal(0, 2, n * n),
            built=built.ravel(), volume=(built * C.CELL_M ** 2 * (8 + 20 * built)).ravel(), smod=smod.ravel(),
            canopy=canopy.ravel(), tree_h=np.full(n * n, 12.0), ndvi=ndvi.ravel(),
            albedo=(0.16 - 0.03 * built).ravel(), emis=np.full(n * n, 0.97), mndwi=np.full(n * n, -0.3),
            gsw=np.zeros(n * n), worldcover=np.full(n * n, 10), pop=(5000 * built).ravel(),
            ta=np.full(n * n, 298.0 + 0.3 * k), qa=np.full(n * n, 0.012), ps=np.full(n * n, 1.0e5),
            u10=np.full(n * n, 3.0), sw_in=np.full(n * n, 650.0), lw_in=np.full(n * n, 380.0),
            slope=np.zeros(n * n), aspect=np.zeros(n * n), z_sd=np.ones(n * n), dist_water=np.full(n * n, 5000.0)))
        df["lst"] = df["ta"] + 5.0                                   # first guess for stability
        ci = T.cell_inputs(df)
        rs_true = 60 + 1500 * sealing_gain * df["built"].values * (1 - df["ndvi"].values) + 200 * (1 - df["ndvi"].values)
        X = T.trm_X(ci["rn"].values, ci["g"].values, ci["ra"].values, rs_true, ci["lam0"].values, ci["rho"].values,
                    ci["dq"].values, ci["sq"].values)
        df["lst"] = df["ta"] + X + rng.normal(0, 0.15, n * n)
        df.to_parquet(C.DATA / name / f"cells_{ep}.parquet")
    years = np.arange(1984, 2026); rows = []
    for y in years:
        for _ in range(4):
            d = pd.Timestamp(f"{y}-07-01") + pd.Timedelta(days=int(rng.integers(0, 60)))
            wind = rng.gamma(4, 0.8)
            rows.append(dict(date=d, sensor="LC08" if y > 2013 else "LT05",
                             suhi=2.0 + 0.03 * (y - 1984) + (0.8 if y >= 2005 else 0) - 0.15 * wind + rng.normal(0, 0.4),
                             rhi=0.5 + 0.01 * (y - 1984) - 0.05 * wind + rng.normal(0, 0.3), _wind=wind))
    sc = pd.DataFrame(rows); sc.drop(columns="_wind").to_parquet(C.DATA / name / "scenes.parquet")
    days = pd.date_range("1981-01-01", "2025-12-31")
    pw = pd.DataFrame(dict(T2M_MAX=25 + 8 * np.sin(2 * np.pi * (days.dayofyear - 110) / 365) + rng.normal(0, 2, len(days)),
                           WS10M=rng.gamma(4, 0.8, len(days)), GWETTOP=np.clip(rng.normal(0.5, 0.1, len(days)), 0, 1),
                           ALLSKY_SFC_SW_DWN=np.clip(rng.normal(22, 4, len(days)), 0, None), RH2M=rng.normal(60, 10, len(days))), index=days)
    w = sc.set_index("date")["_wind"]; pw.loc[w.index.unique(), "WS10M"] = w.groupby(level=0).mean().values
    pw.to_parquet(C.DATA / name / "power_daily.parquet")


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    return bool(cond)


def unit_tests():
    ok = True
    # 1. TRM inversion
    atm = T.atmosphere(np.array([300.0, 300.0]), np.array([0.012, 0.012]), np.array([1e5, 1e5]))
    X = np.array([5.0, 25.0]); rn = np.array([550.0, 550.0]); g = np.array([80.0, 80.0]); ra = np.array([40.0, 40.0])
    rs, rae = T.diagnose_rs(X, rn, g, ra, atm["lam0"], atm["rho"], atm["dq"], atm["sq"])
    back = T.trm_X(rn, g, rae, rs, atm["lam0"], atm["rho"], atm["dq"], atm["sq"])
    ok &= check("TRM inversion reproduces X (incl. closure case)", np.allclose(back, X, atol=1e-6), f"rs={rs.round(1)}, ra_eff={rae.round(1)}")
    # 2. Shapley exactness
    A = dict(X=4.0, rn=500.0, g=70.0, ra=50.0, ra_adj=0.0, rs=150.0, **{k: float(v[0]) for k, v in atm.items()})
    B = dict(A, rn=520.0, g=110.0, ra=80.0, ra_adj=5.0, rs=400.0, lam0=A["lam0"] * 1.01)
    phi = T.shapley(A, B)
    ok &= check("Shapley values add up to the modelled change", abs(sum(phi.values()) - (T.X_of(B) - T.X_of(A))) < 1e-9)
    # 3. DML recovers a known effect
    n = 6000; W = rng.normal(size=(n, 3)); D = np.column_stack([np.sin(W[:, 0]) + rng.normal(0, 1, n), W[:, 1] ** 2 + rng.normal(0, 1, n)])
    Y = 0.30 * D[:, 0] - 0.30 * D[:, 1] + np.cos(W[:, 0]) + W[:, 2] + rng.normal(0, 0.5, n)
    th, se, _ = CM.plr_dml(Y, D, W, (np.arange(n) // 60).astype(str))
    ok &= check("DML recovers +0.30 and -0.30", np.all(np.abs(th - [0.30, -0.30]) < 4 * se), f"theta={th.round(3)}, se={se.round(3)}")
    # 4. change points
    y = np.r_[rng.normal(0, 0.3, 20), rng.normal(1.5, 0.3, 22)]
    t, K, p = S.pettitt(y); bp = S.pelt(y)
    ok &= check("Pettitt and PELT locate a known break", (t + 1 == 20) and (20 in bp) and p < 0.01, f"pettitt={t + 1}, pelt={bp}")
    return ok


def pipeline_test():
    zones = [("Alpha", "Temperate", 1.0), ("Beta", "Continental", 1.6), ("Gamma", "Tropical", 0.4)]
    for nm, z, g in zones:
        synthetic_city(nm, z, sealing_gain=g)
    pd.DataFrame(dict(name=[z[0] for z in zones], lon=0, lat=0, radius_km=25, zone=[z[1] for z in zones])).to_csv(C.DATA / "city_regions.csv", index=False)
    import suhi63_run_all
    suhi63_run_all.main()
    a = pd.read_csv(C.OUT / "attribution.csv")
    ok = check("attribution: Shapley terms + residual = observed", np.allclose(
        a[[f"SUHI_{k}" for k in T.PLAYERS]].sum(axis=1) + a["SUHI_residual"], a["SUHI_observed"], atol=1e-6))
    for f in ("epoch_heat_islands.csv", "series_diagnostics.csv", "impervious_share_SUHI_c1986-c2024.csv",
              "causal_pooled.csv", "scenarios_exposure_city.csv", "weather_pooled.csv"):
        ok &= check(f"wrote {f}", (C.OUT / f).exists())
    print("\n(synthetic) impervious share table:\n", pd.read_csv(C.OUT / "impervious_share_SUHI_c1986-c2024.csv").round(3).to_string(index=False))
    return ok


if __name__ == "__main__":
    print("SUHI_RHI_63 self-test on SYNTHETIC data -- these numbers are not study results\n")
    ok = unit_tests() & pipeline_test()
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED"); print("workspace:", TMP)
    sys.exit(0 if ok else 1)
