"""
SUHI_RHI_63 -- step 2: urban and rural heat islands, trends, change points, co-evolution.

Implements Methods "Urban and rural heat islands" (equations 1-3) and
"Change points and urban-rural co-evolution" (equation 9):
  * land/water mask, elevation adjustment with a robust (Huber) lapse rate over the rural background;
  * rural background (< 2 % built-up), rural settlements (>= 10 % built-up) and the urban core
    (GHSL urban centre with >= 100 cells in every epoch, else the contiguous >= 25 % built-up cluster);
  * composite SUHI (mean core T* minus median background T*) and cell RHI (T* minus the median
    background T* within 5 km);
  * season-year series (median of scene values), Theil-Sen trends with Hamed-Rao Mann-Kendall tests,
    Pettitt and PELT change points, correlation of annual changes, lagged correlations and
    Liang-Kleeman information flow.
"""
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.linear_model import HuberRegressor

from suhi63_config import (DATA, OUT, EPOCHS, CELL_M, BG_MAX_BUILT, SETTLEMENT_MIN_BUILT, CORE_MIN_CELLS,
                           CORE_FALLBACK_BUILT, RHI_RADIUS_M, MIN_COVER_EPOCH)
import suhi63_stats as S

URBAN_CENTRE, URBAN_CLUSTER_MIN, RURAL_MAX = 30, 21, 13     # GHSL SMOD codes


# ---------------------------------------------------------------- loading
def load_cells(city, epoch):
    """Read a cell table and add projected metre coordinates and integer grid indices."""
    df = pd.read_parquet(DATA / city / f"cells_{epoch}.parquet")
    lon0, lat0 = df["longitude"].median(), df["latitude"].median()
    df["x_m"] = (df["longitude"] - lon0) * 111320 * np.cos(np.radians(lat0))
    df["y_m"] = (df["latitude"] - lat0) * 110540
    df["col"] = np.round(df["x_m"] / CELL_M).astype(int)
    df["row"] = np.round(df["y_m"] / CELL_M).astype(int)
    df["cell_id"] = df["col"].astype(str) + "_" + df["row"].astype(str)
    return df


def land_mask(df):
    """Water: modified NDWI > 0, JRC surface-water occurrence >= 50 % or WorldCover class 80."""
    water = (df.get("mndwi", -1) > 0) | (df.get("gsw", 0) >= 50) | (df.get("worldcover", 0) == 80)
    return ~water & df["lst"].notna()


# ---------------------------------------------------------------- classes
def _largest_component(mask_df, rows, cols):
    if mask_df.sum() == 0:
        return mask_df
    r0, c0 = rows.min(), cols.min()
    grid = np.zeros((rows.max() - r0 + 1, cols.max() - c0 + 1), bool)
    grid[rows[mask_df] - r0, cols[mask_df] - c0] = True
    lab, n = ndimage.label(grid)
    if n == 0:
        return mask_df
    sizes = ndimage.sum(grid, lab, range(1, n + 1))
    keep = lab == (np.argmax(sizes) + 1)
    return pd.Series(keep[rows - r0, cols - c0], index=mask_df.index) & mask_df


def classify(df, centre_ok_all_epochs=True):
    """Add boolean columns bg, settlement and core (Methods)."""
    land = land_mask(df)
    rural = df["smod"] <= RURAL_MAX
    df["bg"] = land & rural & (df["built"] < BG_MAX_BUILT)
    df["settlement"] = land & rural & (df["built"] >= SETTLEMENT_MIN_BUILT)
    centre = land & (df["smod"] == URBAN_CENTRE)
    rows, cols = df["row"].values, df["col"].values
    if centre_ok_all_epochs and centre.sum() >= CORE_MIN_CELLS:
        df["core"] = _largest_component(centre, rows, cols)
    else:
        df["core"] = _largest_component(land & (df["smod"] >= URBAN_CLUSTER_MIN) & (df["built"] >= CORE_FALLBACK_BUILT), rows, cols)
    df["land"] = land
    return df


def lapse_adjust(df):
    """Equation 1: T* = Ts - Gamma (z - z_ref), Gamma from a Huber regression over the background."""
    bg = df["bg"] & df["z"].notna()
    hub = HuberRegressor().fit(df.loc[bg, ["z"]].values, df.loc[bg, "lst"].values)
    gamma = hub.coef_[0]; zref = df.loc[bg, "z"].median()
    df["tstar"] = df["lst"] - gamma * (df["z"] - zref)
    df.attrs["lapse_K_per_m"] = gamma
    return df


def suhi_composite(df, core=None, bg=None):
    """Equation 2."""
    core = df["core"] if core is None else core
    bg = df["bg"] if bg is None else bg
    return df.loc[core, "tstar"].mean() - df.loc[bg, "tstar"].median()


def rhi_cells(df, cells=None, bg=None, radius=RHI_RADIUS_M):
    """Equation 3: RHI of each settlement cell against the median background T* within 5 km."""
    cells = df["settlement"] if cells is None else cells
    bg = df["bg"] if bg is None else bg
    tree = cKDTree(df.loc[bg, ["x_m", "y_m"]].values)
    tb = df.loc[bg, "tstar"].values
    out = pd.Series(np.nan, index=df.index)
    for i, nb in zip(df.index[cells], tree.query_ball_point(df.loc[cells, ["x_m", "y_m"]].values, radius)):
        if len(nb) >= 5:
            out[i] = df.at[i, "tstar"] - np.median(tb[nb])
    return out


def epoch_summary(city):
    """Composite SUHI and RHI for every epoch with the masks of that epoch."""
    rows = []
    for ep in EPOCHS:
        f = DATA / city / f"cells_{ep}.parquet"
        if not f.exists():
            continue
        df = lapse_adjust(classify(load_cells(city, ep)))
        cover = df["land"].mean()
        rows.append(dict(city=city, epoch=ep, cover=cover, valid=cover >= MIN_COVER_EPOCH,
                         suhi=suhi_composite(df), rhi=np.nanmean(rhi_cells(df)),
                         n_core=int(df["core"].sum()), n_settle=int(df["settlement"].sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- time series
def season_year_series(scenes):
    """Season-year medians of scene SUHI and RHI (scenes already screened for >= 30 % clear classes)."""
    scenes = scenes.copy(); scenes["year"] = pd.to_datetime(scenes["date"]).dt.year
    return scenes.groupby("year")[["suhi", "rhi"]].median()


def series_diagnostics(city, ann):
    """Trends, change points and co-evolution for one city-region."""
    y = ann.index.values.astype(float); out = dict(city=city)
    for v in ("suhi", "rhi"):
        t = S.sen_trend(y, ann[v].values)
        out.update({f"{v}_{k}": val for k, val in t.items()})
        s = ann[v].dropna()
        if len(s) >= 10:
            k, K, p = S.pettitt(s.values)
            out[f"{v}_pettitt_year"] = int(s.index[k + 1]); out[f"{v}_pettitt_p"] = p
            out[f"{v}_pelt_years"] = ";".join(str(int(s.index[b])) for b in S.pelt(s.values))
    both = ann.dropna()
    if len(both) >= 10:
        d = both.diff().dropna()
        out["r_annual_changes"] = d["suhi"].corr(d["rhi"])
        for lag in (1, 2, 3):
            out[f"r_lag{lag}"] = both["suhi"].corr(both["rhi"].shift(-lag))
        out["trend_ratio_rural_urban"] = out["rhi_slope_dec"] / out["suhi_slope_dec"] if out["suhi_slope_dec"] else np.nan
        dt = both - both.rolling(5, center=True, min_periods=3).mean()
        dt = dt.dropna()
        if len(dt) >= 8:
            out["LK_suhi_to_rhi"] = S.liang_kleeman(dt["rhi"].values, dt["suhi"].values)
            out["LK_rhi_to_suhi"] = S.liang_kleeman(dt["suhi"].values, dt["rhi"].values)
    return out


def run(cities):
    ep, diag = [], []
    for c in cities:
        ep.append(epoch_summary(c))
        f = DATA / c / "scenes.parquet"
        if f.exists():
            diag.append(series_diagnostics(c, season_year_series(pd.read_parquet(f))))
    ep = pd.concat(ep); diag = pd.DataFrame(diag)
    ep.to_csv(OUT / "epoch_heat_islands.csv", index=False); diag.to_csv(OUT / "series_diagnostics.csv", index=False)
    return ep, diag


if __name__ == "__main__":
    meta = pd.read_csv(DATA / "city_regions.csv")
    run(meta["name"].tolist())
