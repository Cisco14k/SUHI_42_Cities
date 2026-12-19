"""
SUHI_RHI_63 -- step 5: weather response of the islands (equation 12).

Scene-level SUHI and RHI are regressed, city by city, on the same-day anomaly of maximum temperature,
the 7-day antecedent anomaly of surface soil wetness (per +0.1), 10-m wind speed, the shortwave anomaly,
a linear year term and sensor indicators, with Newey-West standard errors. Anomalies are relative to the
1991-2020 calendar-day climatology of NASA POWER at the centre. Sensitivities are pooled by zone with
random effects and related to the aerodynamic share of the c.2024 SUHI by weighted meta-regression,
including the wind-withheld share, a mean-wind covariate and the roughness contrast (Supplementary Table 15).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from suhi63_config import DATA, OUT
import suhi63_stats as S

MIN_SCENES = 40


def anomalies(power):
    """Calendar-day 1991-2020 climatology anomalies of NASA POWER variables."""
    p = power.copy(); doy = p.index.dayofyear
    base = p.loc["1991":"2020"]
    clim = base.groupby(base.index.dayofyear).mean().rolling(31, center=True, min_periods=1).mean()
    an = p - clim.reindex(doy).values
    out = pd.DataFrame(index=p.index)
    out["tmax_anom"] = an["T2M_MAX"]
    out["wet7_anom"] = an["GWETTOP"].shift(1).rolling(7, min_periods=5).mean() / 0.1   # per +0.1
    out["wind"] = p["WS10M"]
    out["sw_anom"] = an["ALLSKY_SFC_SW_DWN"]
    return out


def city_weather_model(scenes, power, var="suhi"):
    """Equation 12 for one city-region; returns coefficients and Newey-West standard errors."""
    sc = scenes.copy(); sc["date"] = pd.to_datetime(sc["date"])
    X = anomalies(power).reindex(sc["date"]).reset_index(drop=True)
    d = pd.concat([sc[[var, "sensor"]].reset_index(drop=True), X], axis=1)
    d["year_c"] = sc["date"].dt.year.values - 2000
    d = d.dropna()
    if len(d) < MIN_SCENES:
        return None
    Z = pd.get_dummies(d["sensor"], prefix="s", drop_first=True, dtype=float)
    Xm = sm.add_constant(pd.concat([d[["tmax_anom", "wet7_anom", "wind", "sw_anom", "year_c"]], Z], axis=1))
    lags = int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
    fit = sm.OLS(d[var].values, Xm).fit(cov_type="HAC", cov_kwds={"maxlags": max(lags, 1)})
    out = {"n": len(d)}
    for k in ("tmax_anom", "wet7_anom", "wind", "sw_anom", "year_c"):
        out[k] = fit.params[k]; out[k + "_se"] = fit.bse[k]
    out["trend_dec"] = 10 * out["year_c"]; out["trend_dec_se"] = 10 * out["year_c_se"]
    return out


def run(meta, aero_share=None):
    rows = []
    for _, r in meta.iterrows():
        f, p = DATA / r["name"] / "scenes.parquet", DATA / r["name"] / "power_daily.parquet"
        if not (f.exists() and p.exists()):
            continue
        sc, pw = pd.read_parquet(f), pd.read_parquet(p)
        for var in ("suhi", "rhi"):
            m = city_weather_model(sc, pw, var)
            if m:
                rows.append(dict(city=r["name"], zone=r["zone"], island=var, **m))
    tab = pd.DataFrame(rows); tab.to_csv(OUT / "weather_city.csv", index=False)
    pooled = []
    for (isl, z), g in list(tab.groupby(["island", "zone"])) + [((i, "All"), g) for i, g in tab.groupby("island")]:
        for k in ("wind", "wet7_anom", "tmax_anom", "sw_anom", "trend_dec"):
            pooled.append(dict(island=isl, zone=z, term=k, **S.dersimonian_laird(g[k], g[k + "_se"])))
    pooled = pd.DataFrame(pooled); pooled.to_csv(OUT / "weather_pooled.csv", index=False)
    if aero_share is not None:   # columns city, share, share_wind3, mean_wind, dlnz
        m = tab[tab.island == "suhi"].merge(aero_share, on="city")
        mr = {k: S.meta_regression(m["wind"], m["wind_se"], m[k]) for k in ("share", "share_wind3", "dlnz") if k in m}
        pd.DataFrame(mr).T.to_csv(OUT / "wind_meta_regression.csv")
    return tab, pooled


if __name__ == "__main__":
    run(pd.read_csv(DATA / "city_regions.csv"))
