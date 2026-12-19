"""
SUHI_RHI_63 -- run steps 2-6 for every city-region in data/city_regions.csv.

Inputs: the tables written by step 1 (suhi63_01_data_acquisition.py).
Outputs (results/): epoch heat islands, series diagnostics, Shapley attribution of the
c.1986-2024 and c.2000-2024 changes, impervious shares with closure sensitivity, causal estimates
pooled by zone, weather sensitivities, scenario cooling and surface-temperature exposure.

city_regions.csv columns: name, lon, lat, radius_km, zone (Tropical/Arid/Temperate/Continental).
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import suhi63_config as C
import suhi63_02_heat_islands as HI
import suhi63_03_trm_attribution as T
import suhi63_04_causal_ml as CM
import suhi63_05_weather_response as WR
import suhi63_06_scenarios_exposure as SC


def prepare(city, epoch):
    df = HI.load_cells(city, epoch)
    df = HI.lapse_adjust(HI.classify(df))
    return df, T.cell_inputs(df)


def near_settlements(df, settle, bg, radius=C.RHI_RADIUS_M):
    """Background cells within 5 km of any settlement cell (the RHI references)."""
    if settle.sum() == 0:
        return bg
    tree = cKDTree(df.loc[settle, ["x_m", "y_m"]].values)
    d, _ = tree.query(df[["x_m", "y_m"]].values, distance_upper_bound=radius)
    return bg & np.isfinite(d)


def attribution_for_city(city, e0="c1986", e1="c2024"):
    d0, c0 = prepare(city, e0); d1, c1 = prepare(city, e1)
    m = d0[["cell_id"]].reset_index().merge(d1[["cell_id"]].reset_index(), on="cell_id", suffixes=("_0", "_1"))
    i0, i1 = m["index_0"].values, m["index_1"].values
    A0, A1 = d0.loc[i0].reset_index(drop=True), d1.loc[i1].reset_index(drop=True)
    C0, C1 = c0.loc[i0].reset_index(drop=True), c1.loc[i1].reset_index(drop=True)
    core = A1["core"].values                                   # fixed c.2024 core
    bg_both = (A0["bg"] & A1["bg"]).values                     # persistent background
    settle = A1["settlement"].values
    out = {"city": city, "period": f"{e0}-{e1}"}
    suhi = T.attribute_change(C0, C1, core, bg_both, bg_both)
    out.update({f"SUHI_{k}": v for k, v in suhi.items()})
    if settle.sum() >= 20:
        r0 = near_settlements(A0, pd.Series(settle), A0["bg"]).values
        r1 = near_settlements(A1, pd.Series(settle), A1["bg"]).values
        rhi = T.attribute_change(C0, C1, settle, r0, r1)
        out.update({f"RHI_{k}": v for k, v in rhi.items()})
    for variant in ("effective", "no_adjustment"):
        v = T.attribute_change(C0, C1, core, bg_both, bg_both, closure=variant)
        out[f"SUHI_ra_{variant}"], out[f"SUHI_rs_{variant}"] = v["ra"], v["rs"]
    fd = CM.build_first_difference(A0, A1, C0, C1, A0["bg"].values, A1["bg"].values)
    return out, fd, (A1, C1)


def main():
    meta = pd.read_csv(C.DATA / "city_regions.csv")
    cities = meta["name"].tolist()
    HI.run(cities)
    attr, causal, scen = [], [], []
    for _, r in meta.iterrows():
        try:
            for e0 in ("c1986", "c2000"):
                a, fd, (A1, C1) = attribution_for_city(r["name"], e0)
                a["zone"] = r["zone"]; attr.append(a)
                if e0 == "c1986":
                    eff = CM.first_difference_dml(fd)
                    for t, v in eff.items():
                        causal.append(dict(city=r["name"], zone=r["zone"], treatment=t, **v))
                    # scenarios and exposure c.2024
                    bg_state = T.aggregate_state(C1, A1["bg"].values)
                    theta = eff["d_ISA"]["theta"]
                    sc = SC.scenarios(A1, C1, bg_state, theta)
                    hi = (A1["tstar"] - A1.loc[A1["bg"], "tstar"].median()).values
                    pop = A1["pop"].values * A1["built"].values / max(A1["built"].mean(), 1e-6)
                    urban = (A1["smod"] >= HI.URBAN_CLUSTER_MIN).values
                    for dom, msk in (("urban", urban), ("settlements", A1["settlement"].values)):
                        ex0 = SC.exposure(hi[msk], pop[msk])
                        ex1 = SC.exposure(hi[msk], pop[msk], sc["package_joint"].values[msk])
                        for t in C.EXPOSURE_THRESHOLDS:
                            scen.append(dict(city=r["name"], zone=r["zone"], domain=dom, threshold=t,
                                             before=ex0[t]["before"], after=ex1[t]["after"], reduction_pct=ex1[t]["reduction_pct"],
                                             **{k: SC.S.weighted_median(sc[k].values[msk], pop[msk]) for k in sc.columns}))
        except FileNotFoundError as e:
            print("skip", r["name"], e)
    attr = pd.DataFrame(attr); attr.to_csv(C.OUT / "attribution.csv", index=False)
    for per, g in attr.groupby("period"):
        sh = T.impervious_share(g.rename(columns={"SUHI_ra": "ra", "SUHI_rs": "rs"}), "zone")
        sh.to_csv(C.OUT / f"impervious_share_SUHI_{per}.csv", index=False)
        share = lambda a, s: g[s].mean() / (g[a].mean() + g[s].mean())
        sens = {"reference (adjustment as separate player / model error)": share("SUHI_ra", "SUHI_rs"),
                "effective r_a (one player)": share("SUHI_ra_effective", "SUHI_rs_effective"),
                "cells without adjustment": share("SUHI_ra_no_adjustment", "SUHI_rs_no_adjustment")}
        pd.Series(sens).to_csv(C.OUT / f"impervious_share_closure_sensitivity_{per}.csv")
    causal = pd.DataFrame(causal); causal.to_csv(C.OUT / "causal_city.csv", index=False)
    pd.concat([CM.pool_by_zone(g).assign(treatment=t) for t, g in causal.groupby("treatment")]).to_csv(C.OUT / "causal_pooled.csv", index=False)
    pd.DataFrame(scen).to_csv(C.OUT / "scenarios_exposure_city.csv", index=False)
    WR.run(meta)
    print("done; tables in", C.OUT)


if __name__ == "__main__":
    main()
