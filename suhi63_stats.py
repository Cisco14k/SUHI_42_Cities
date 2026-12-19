"""
SUHI_RHI_63 -- statistical utilities shared by the analysis modules.

Theil-Sen trends with the Hamed-Rao autocorrelation-corrected Mann-Kendall test,
the Pettitt test (equation 9), PELT change points, Liang-Kleeman information flow,
DerSimonian-Laird random effects, weighted meta-regression and bootstrap summaries.
No external change-point or Mann-Kendall package is required.
"""
import numpy as np
import pandas as pd
from scipy import stats

from suhi63_config import SEED, N_BOOT


# ----------------------------------------------------------------- trends
def mann_kendall_hamed_rao(y, alpha_acf=0.05):
    """Mann-Kendall test with the Hamed & Rao (1998) variance correction for autocorrelation.
    Returns (S, z, p)."""
    y = np.asarray(y, float); y = y[np.isfinite(y)]; n = len(y)
    if n < 4:
        return np.nan, np.nan, np.nan
    s = sum(np.sign(y[j] - y[i]) for i in range(n - 1) for j in range(i + 1, n))
    _, counts = np.unique(y, return_counts=True)
    var_s = (n * (n - 1) * (2 * n + 5) - np.sum(counts * (counts - 1) * (2 * counts + 5))) / 18.0
    # detrended ranks -> significant autocorrelations
    slope = stats.theilslopes(y, np.arange(n))[0]
    r = stats.rankdata(y - slope * np.arange(n))
    r = r - r.mean()
    acf = np.array([np.sum(r[:n - k] * r[k:]) / np.sum(r * r) for k in range(1, n - 1)])
    bound = stats.norm.ppf(1 - alpha_acf / 2) / np.sqrt(n)
    k = np.arange(1, n - 1)
    sig = np.abs(acf) > bound
    corr = 1 + 2 / (n * (n - 1) * (n - 2)) * np.sum(((n - k) * (n - k - 1) * (n - k - 2) * acf)[sig])
    var_s *= max(corr, 1e-6)
    z = (s - np.sign(s)) / np.sqrt(var_s) if s != 0 else 0.0
    return s, z, 2 * (1 - stats.norm.cdf(abs(z)))


def sen_trend(years, y):
    """Theil-Sen slope (per decade) with Hamed-Rao Mann-Kendall p-value."""
    years = np.asarray(years, float); y = np.asarray(y, float)
    ok = np.isfinite(y)
    if ok.sum() < 8:
        return dict(slope_dec=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=int(ok.sum()))
    sl, ic, lo, hi = stats.theilslopes(y[ok], years[ok], 0.95)
    _, _, p = mann_kendall_hamed_rao(y[ok])
    return dict(slope_dec=10 * sl, lo=10 * lo, hi=10 * hi, p=p, n=int(ok.sum()))


# ----------------------------------------------------------------- change points
def pettitt(y):
    """Pettitt test (equation 9). Returns (index of last point before the change, K, p)."""
    y = np.asarray(y, float); n = len(y)
    sgn = np.sign(y[None, :] - y[:, None])          # sgn(y_j - y_i)
    U = np.array([sgn[:t + 1, t + 1:].sum() for t in range(n - 1)])
    t = int(np.argmax(np.abs(U))); K = np.abs(U[t])
    p = min(1.0, 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2)))
    return t, K, p


def pelt(y, min_size=5, penalty=None):
    """Pruned exact linear time change points with an L2 cost and penalty 3 sigma^2 ln n,
    sigma from the median absolute deviation of first differences. Returns breakpoints
    (indices where a new segment starts)."""
    y = np.asarray(y, float); n = len(y)
    if penalty is None:
        sigma = np.median(np.abs(np.diff(y) - np.median(np.diff(y)))) / 0.6745 / np.sqrt(2)
        penalty = 3 * sigma ** 2 * np.log(n)
    cs = np.concatenate([[0], np.cumsum(y)]); cs2 = np.concatenate([[0], np.cumsum(y ** 2)])
    cost = lambda a, b: cs2[b] - cs2[a] - (cs[b] - cs[a]) ** 2 / (b - a)
    F = np.full(n + 1, np.inf); F[0] = -penalty; last = np.zeros(n + 1, int); R = [0]
    for t in range(1, n + 1):
        cand = [(F[s] + cost(s, t) + penalty, s) for s in R if t - s >= min_size and np.isfinite(F[s])]
        if cand:
            F[t], last[t] = min(cand)
            R = [s for s in R if t - s < min_size or not np.isfinite(F[s]) or F[s] + cost(s, t) <= F[t]]
        R.append(t)
    bps, t = [], n
    while t > 0:
        s = last[t]
        if s > 0:
            bps.append(s)
        t = s
    return sorted(bps)


# ----------------------------------------------------------------- co-evolution
def liang_kleeman(x1, x2, dt=1.0):
    """Bivariate Liang-Kleeman information flow from x2 to x1 (Liang 2014),
    estimated from Euler forward differences. Returns T_{2->1} (nats per unit time)."""
    x1 = np.asarray(x1, float); x2 = np.asarray(x2, float)
    d1 = (x1[1:] - x1[:-1]) / dt
    x1, x2 = x1[:-1], x2[:-1]
    C = np.cov(np.vstack([x1, x2]))
    C11, C12, C22 = C[0, 0], C[0, 1], C[1, 1]
    C1d1 = np.cov(x1, d1)[0, 1]; C2d1 = np.cov(x2, d1)[0, 1]
    return (C11 * C12 * C2d1 - C12 ** 2 * C1d1) / (C11 ** 2 * C22 - C11 * C12 ** 2)


# ----------------------------------------------------------------- pooling
def dersimonian_laird(est, se):
    """Random-effects pooled estimate (DerSimonian-Laird). Returns dict with mean, se, CI, tau2, I2, k."""
    est = np.asarray(est, float); se = np.asarray(se, float)
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    est, se = est[ok], se[ok]; k = len(est)
    if k == 0:
        return dict(mean=np.nan, se=np.nan, lo=np.nan, hi=np.nan, tau2=np.nan, I2=np.nan, k=0)
    w = 1 / se ** 2; m_fe = np.sum(w * est) / w.sum()
    Q = np.sum(w * (est - m_fe) ** 2); dfree = k - 1
    c = w.sum() - np.sum(w ** 2) / w.sum()
    tau2 = max(0.0, (Q - dfree) / c) if k > 1 else 0.0
    ws = 1 / (se ** 2 + tau2); m = np.sum(ws * est) / ws.sum(); s = np.sqrt(1 / ws.sum())
    I2 = max(0.0, (Q - dfree) / Q) if Q > 0 else 0.0
    return dict(mean=m, se=s, lo=m - 1.96 * s, hi=m + 1.96 * s, tau2=tau2, I2=I2, k=k)


def meta_regression(est, se, x, tau2=None):
    """Weighted (random-effects) meta-regression of est on x. Returns slope, se, p."""
    import statsmodels.api as sm
    est, se, x = map(lambda a: np.asarray(a, float), (est, se, x))
    ok = np.isfinite(est) & np.isfinite(se) & np.isfinite(x)
    if tau2 is None:
        tau2 = dersimonian_laird(est[ok], se[ok])["tau2"]
    w = 1 / (se[ok] ** 2 + tau2)
    fit = sm.WLS(est[ok], sm.add_constant(x[ok]), weights=w).fit()
    return dict(slope=fit.params[1], se=fit.bse[1], p=fit.pvalues[1], n=int(ok.sum()))


# ----------------------------------------------------------------- summaries
def boot_ci(x, stat=np.median, n=N_BOOT, seed=SEED):
    """Statistic with a 95 % bootstrap interval over city-regions."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    b = np.array([stat(rng.choice(x, len(x))) for _ in range(n)])
    return stat(x), np.percentile(b, 2.5), np.percentile(b, 97.5)


def weighted_median(x, w):
    x = np.asarray(x, float); w = np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return np.nan
    o = np.argsort(x[ok]); cw = np.cumsum(w[ok][o])
    return x[ok][o][np.searchsorted(cw, 0.5 * cw[-1])]
