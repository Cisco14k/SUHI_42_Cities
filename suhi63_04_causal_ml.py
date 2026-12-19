"""
SUHI_RHI_63 -- step 4: causal machine learning.

Implements Methods "Causal machine learning" (equations 10-11):
  * first-difference partially linear double machine learning (DML) of the change in heat-island
    intensity on the changes in impervious cover (per ten percentage points) and ln z0m (per unit),
    LightGBM nuisance models, five-fold cross-fitting on 2-km spatial blocks, block-clustered errors;
  * cross-sectional DML for each epoch; NDVI/albedo controls, building- versus tree-driven roughness,
    cells without canopy or building change, the c.1986-2000 placebo and robustness values;
  * DerSimonian-Laird pooling by climate zone;
  * an R-learner causal forest on pooled orthogonalized residuals with city-grouped, out-of-city
    folds; best linear predictor, sorted group effects, R-loss and extrapolation share;
  * the heat cost of outward versus upward growth.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy import stats
from sklearn.model_selection import GroupKFold

import suhi63_config as C
import suhi63_stats as S

BASE_W = ["z", "slope", "aspect", "z_sd", "dist_water", "bin5_x", "bin5_y"]


def spatial_blocks(df, size=C.BLOCK_M):
    return (np.floor(df["x_m"] / size).astype(int).astype(str) + "_" + np.floor(df["y_m"] / size).astype(int).astype(str)).values


def _crossfit(X, y, groups, folds=C.DML_FOLDS, seed=C.SEED):
    pred = np.zeros(len(y))
    for k, (tr, te) in enumerate(GroupKFold(n_splits=folds).split(X, y, groups)):
        m = LGBMRegressor(random_state=seed + k, **C.LGBM_PARAMS).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return y - pred


def plr_dml(Y, D, W, groups):
    """Partially linear DML (eq. 10) with several treatments. Returns (theta, cluster-robust se, residuals)."""
    Y = np.asarray(Y, float); D = np.atleast_2d(np.asarray(D, float).T).T; W = np.asarray(W, float)
    Yt = _crossfit(W, Y, groups)
    Dt = np.column_stack([_crossfit(W, D[:, j], groups) for j in range(D.shape[1])])
    XtX = Dt.T @ Dt; theta = np.linalg.solve(XtX, Dt.T @ Yt)
    e = Yt - Dt @ theta
    meat = np.zeros_like(XtX)
    for g in np.unique(groups):
        s = (Dt[groups == g] * e[groups == g, None]).sum(0); meat += np.outer(s, s)
    G = len(np.unique(groups)); n, k = Dt.shape
    meat *= G / (G - 1) * (n - 1) / (n - k)
    V = np.linalg.solve(XtX, np.linalg.solve(XtX, meat).T)
    return theta, np.sqrt(np.diag(V)), (Yt, Dt)


def robustness_value(t, dof, q=1.0, alpha=None):
    """Cinelli & Hazlett (2020) robustness value: partial R2 an omitted confounder needs with both
    treatment and outcome to remove the estimate (q = 1)."""
    f = q * abs(t) / np.sqrt(dof)
    return 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)


def _sample(df, n=C.DML_MAX_CELLS, seed=C.SEED):
    return df.sample(n, random_state=seed) if len(df) > n else df


def build_first_difference(early, late, ci_early, ci_late, bg_early, bg_late):
    """Cell table of changes between two epochs for land cells (same cell_id in both)."""
    e = early.assign(HI=early["tstar"] - early.loc[bg_early, "tstar"].median(), ISA=ci_early["isa"], lnz=ci_early["ln_z0m"])
    l = late.assign(HI=late["tstar"] - late.loc[bg_late, "tstar"].median(), ISA=ci_late["isa"], lnz=ci_late["ln_z0m"])
    keep = ["cell_id", "HI", "ISA", "lnz", "ndvi", "albedo", "canopy", "built", "x_m", "y_m"] + [w for w in BASE_W if w in e]
    m = e[keep].merge(l[["cell_id", "HI", "ISA", "lnz", "ndvi", "albedo", "canopy", "built"]], on="cell_id", suffixes=("_0", "_1"))
    for v in ("HI", "ISA", "lnz", "ndvi", "albedo", "canopy", "built"):
        m[f"d_{v}"] = m[f"{v}_1"] - m[f"{v}_0"]
    m["bin5_x"] = np.floor(m["x_m"] / 5000); m["bin5_y"] = np.floor(m["y_m"] / 5000)
    return m


def first_difference_dml(fd, extra_w=(), treatments=("d_ISA", "d_lnz")):
    """Effects of +10 pp ISA and +1 ln z0m on the change in heat-island intensity."""
    fd = _sample(fd.dropna(subset=["d_HI"] + list(treatments)))
    W = fd[[w for w in BASE_W if w in fd] + ["ISA_0", "lnz_0"] + list(extra_w)].values
    D = fd[list(treatments)].values.copy()
    if "d_ISA" in treatments:
        D[:, list(treatments).index("d_ISA")] *= 10          # per ten percentage points
    groups = spatial_blocks(fd)
    th, se, _ = plr_dml(fd["d_HI"].values, D, W, groups)
    dof = len(fd) - len(th) - W.shape[1]
    return {t: dict(theta=th[i], se=se[i], t=th[i] / se[i], rv=robustness_value(th[i] / se[i], dof), n=len(fd))
            for i, t in enumerate(treatments)}


def city_causal_effects(fd):
    """Baseline, NDVI/albedo-controlled, building/tree split and restricted-sample models (Supplementary Table 12)."""
    out = {"baseline": first_difference_dml(fd),
           "ndvi_albedo": first_difference_dml(fd, extra_w=("d_ndvi", "d_albedo"))}
    if "d_lnz_build" in fd:
        out["build_tree"] = first_difference_dml(fd, ("d_ndvi", "d_albedo"), ("d_ISA", "d_lnz_build", "d_lnz_tree"))
    out["no_canopy_change"] = first_difference_dml(fd[fd["d_canopy"].abs() < 0.02], ("d_ndvi", "d_albedo"))
    out["no_built_change"] = first_difference_dml(fd[fd["d_built"].abs() < 0.01], ("d_ndvi", "d_albedo"), ("d_lnz",))
    return out


def placebo(fd_8600, fd_0024):
    """Regress the c.1986-2000 change on the c.2000-2024 treatment changes, given the earlier treatments."""
    m = fd_8600[["cell_id", "d_HI", "d_ISA", "d_lnz", "ISA_0", "lnz_0", "x_m", "y_m"] + [w for w in BASE_W if w in fd_8600]].merge(
        fd_0024[["cell_id", "d_ISA", "d_lnz"]].rename(columns={"d_ISA": "fut_ISA", "d_lnz": "fut_lnz"}), on="cell_id")
    m = m.rename(columns={"d_ISA": "past_ISA", "d_lnz": "past_lnz"})
    m["bin5_x"] = np.floor(m["x_m"] / 5000); m["bin5_y"] = np.floor(m["y_m"] / 5000)
    m = _sample(m.dropna())
    W = m[[w for w in BASE_W if w in m] + ["ISA_0", "lnz_0", "past_ISA", "past_lnz"]].values
    D = np.column_stack([10 * m["fut_ISA"], m["fut_lnz"]])
    th, se, _ = plr_dml(m["d_HI"].values, D, W, spatial_blocks(m))
    return dict(placebo_ISA=th[0], se_ISA=se[0], placebo_lnz=th[1], se_lnz=se[1])


def pool_by_zone(tab, est="theta", se="se", zone="zone"):
    rows = [dict(zone="All", **S.dersimonian_laird(tab[est], tab[se]))]
    for z, g in tab.groupby(zone):
        rows.append(dict(zone=z, **S.dersimonian_laird(g[est], g[se])))
    return pd.DataFrame(rows)


# ======================================================================= causal forest (eq. 11)
MODERATORS = ["aridity", "wind_ws", "tmax_ws", "bg_ndvi", "bg_lnz", "bldg_h", "canopy", "z", "other_treatment"]


def r_learner_forest(Yt, Dt, X, city, folds=5, seed=C.SEED):
    """R-learner: tau(x) minimises sum (Yt - tau(x) Dt)^2, fitted as a weighted regression of Yt/Dt on X
    with weights Dt^2, using city-grouped out-of-city folds. Returns out-of-city predictions."""
    tau = np.zeros(len(Yt)); ok = np.abs(Dt) > 1e-6
    pseudo = np.where(ok, Yt / np.where(ok, Dt, 1), 0.0); w = Dt ** 2
    for k, (tr, te) in enumerate(GroupKFold(n_splits=folds).split(X, Yt, city)):
        m = LGBMRegressor(random_state=seed + k, **C.LGBM_PARAMS).fit(X[tr], pseudo[tr], sample_weight=w[tr])
        tau[te] = m.predict(X[te])
    return tau


def evaluate_forest(Yt, Dt, tau, X, city, folds=5):
    """Out-of-city evaluation: BLP heterogeneity loading, sorted group effects (quintiles), R-loss
    reduction relative to a constant effect learned on the training cities, extrapolation share."""
    import statsmodels.api as sm
    Z = np.column_stack([Dt, Dt * (tau - tau.mean())])
    blp = sm.OLS(Yt, Z).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(city)[0]})
    q = pd.qcut(tau, 5, labels=False, duplicates="drop")
    gates = [np.sum(Dt[q == g] * Yt[q == g]) / np.sum(Dt[q == g] ** 2) for g in range(q.max() + 1)]
    rl_forest = rl_const = 0.0; outside = 0
    for tr, te in GroupKFold(n_splits=folds).split(X, Yt, city):
        c = np.sum(Dt[tr] * Yt[tr]) / np.sum(Dt[tr] ** 2)
        rl_const += np.sum((Yt[te] - c * Dt[te]) ** 2); rl_forest += np.sum((Yt[te] - tau[te] * Dt[te]) ** 2)
        lo, hi = np.nanmin(X[tr], 0), np.nanmax(X[tr], 0)
        outside += np.sum(np.any((X[te] < lo) | (X[te] > hi), axis=1))
    return dict(blp_loading=blp.params[1], blp_lo=blp.conf_int()[1][0], blp_hi=blp.conf_int()[1][1],
                blp_t=blp.tvalues[1], gates=gates, r_loss_reduction=1 - rl_forest / rl_const,
                share_outside=outside / len(Yt), tau_p10=np.percentile(tau, 10), tau_p90=np.percentile(tau, 90))


def partial_dependence(tau, X, j, grid=20):
    """Mean predicted effect across quantile bins of moderator j."""
    b = pd.qcut(X[:, j], grid, duplicates="drop")
    return pd.Series(tau).groupby(b, observed=True).mean()


# ======================================================================= growth form
def growth_form_cost(cells, theta_isa, theta_z, roughness_fn, extra=0.10):
    """Heat cost of accommodating 10 % more built volume outward (footprint, fixed height) or upward
    (height, fixed footprint), from the city's causal effects and the modelled ISA and ln z0m changes."""
    b, v, can, th = (cells[k].values for k in ("built", "volume", "canopy", "tree_h"))
    _, z0, _ = roughness_fn(b, v, can, th)
    _, z0_out, _ = roughness_fn(np.minimum(b * (1 + extra), 1), v * (1 + extra), can, th)
    _, z0_up, _ = roughness_fn(b, v * (1 + extra), can, th)
    d_out = theta_isa * (np.minimum(b * (1 + extra), 1) - b) * 10 + theta_z * (np.log(z0_out) - np.log(z0))
    d_up = theta_z * (np.log(z0_up) - np.log(z0))
    return dict(outward=np.nanmean(d_out), upward=np.nanmean(d_up), difference=np.nanmean(d_up - d_out))
