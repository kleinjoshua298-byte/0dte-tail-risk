"""Risk and path metrics on a daily return or P&L series.

table_metrics: the fields of the paper's risk tables (§7-8). pool_metrics: the per-strategy fields the NQ heatmaps gate and
colour on (Figures 5-8). Inputs are daily returns on capital; every ratio is scale-free, so USD P&L gives the same ratios.
Annualisation is x252, risk-free rate 0, threshold 0. Drawdowns are on the cumulative (additive) sum."""
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


def drawdown(r):
    """Closing drawdown path: cumulative sum minus its running peak (peak starts at 0)."""
    eq = np.cumsum(r)
    return eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]


def max_drawdown(r):
    return float(-drawdown(r).min())


def episodes(dd):
    """Depth of each separate drawdown episode."""
    out, cur = [], 0.0
    for v in dd:
        if v < 0:
            cur = min(cur, v)
        elif cur < 0:
            out.append(cur)
            cur = 0.0
    if cur < 0:
        out.append(cur)
    return np.array(out)


def expected_shortfall(r, q=0.05, method="count"):
    """Average loss on the worst days, positive = loss. method 'count': the worst ceil(q n) days (paper eq. 8, used in the
    heatmaps); 'quantile': every day at or below the q-quantile (used in the risk tables)."""
    r = np.asarray(r, float)
    if method == "quantile":
        return float(-r[r <= np.quantile(r, q)].mean())
    k = max(int(np.ceil(q * len(r))), 1)
    return float(-np.sort(r)[:k].mean())


def starr(r, method="count"):
    """Annualised mean / annualised ES 5%."""
    e = expected_shortfall(r, 0.05, method)
    return float(np.sqrt(252) * np.mean(r) / e) if e > 0 else np.nan


def r_squared(r):
    """R² of a straight line fitted to the cumulative series."""
    eq = np.cumsum(r)
    return float(np.corrcoef(np.arange(len(eq)), eq)[0, 1] ** 2) if eq.std() > 0 else np.nan


def months_positive(r, complete_only=False):
    """Share of 21-session blocks with a gain. complete_only drops a trailing block shorter than 21 sessions."""
    r = np.asarray(r, float)
    if complete_only:
        n = len(r) // 21 * 21
        return float((r[:n].reshape(-1, 21).sum(1) > 0).mean()) if n else np.nan
    return float((pd.Series(r).groupby(np.arange(len(r)) // 21).sum() > 0).mean())


def _longest(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def table_metrics(r, market=None):
    """The risk-table fields. market: daily market return on the same sessions (beta, Treynor); optional."""
    r = np.asarray(r, float)
    n, ann, sd = len(r), r.mean() * 252, r.std()
    q5 = np.quantile(r, 0.05)
    es5 = expected_shortfall(r, 0.05, "quantile")
    lpm = lambda k: np.mean(np.maximum(-r, 0) ** k)
    dd = drawdown(r)
    mdd = -dd.min()
    ulcer = np.sqrt((dd ** 2).mean())
    ep = episodes(dd)
    worst3 = -np.sort(ep)[:3].mean() if len(ep) else np.nan
    roll = []
    for s in range(0, n - 63 + 1, 5):
        e = episodes(drawdown(r[s:s + 63]))
        avg = -e.mean() if len(e) else np.nan
        roll.append(r[s:s + 63].mean() * 252 / avg if avg and avg > 0 else np.nan)
    roll = np.array(roll, float)
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    m = pd.Series(r).groupby(np.arange(n) // 21).sum()
    out = dict(ann_ret=ann, sharpe=r.mean() / sd * np.sqrt(252), starr=ann / (es5 * np.sqrt(252)), es5=es5,
               kappa3=r.mean() / lpm(3) ** (1 / 3), kappa4=r.mean() / lpm(4) ** (1 / 4), tail=abs(np.quantile(r, 0.95)) / abs(q5),
               gpr=r.sum() / neg, gpr_monthly=m.sum() / -m[m < 0].sum() if (m < 0).any() else np.inf, omega=pos / neg,
               martin=ann / ulcer, burke=ann / np.sqrt((ep ** 2).sum()), sterling=ann / worst3,
               rolling_sterling_median=np.nanmedian(roll), rolling_sterling_p10=np.nanquantile(roll, 0.10),
               rolling_sterling_last=roll[-1] if len(roll) else np.nan, recovery=r.sum() / mdd, mar=ann / mdd,
               r2=r_squared(r), max_dd=mdd, underwater=_longest(dd < 0))
    if market is not None:
        mk = np.asarray(market, float)
        beta = np.cov(r, mk)[0, 1] / np.var(mk)
        out.update(beta=beta, treynor=ann / beta if beta != 0 else np.nan)
    return out


def pool_metrics(r):
    """Per-strategy fields used by the NQ heatmaps."""
    r = np.asarray(r, float)
    ann, sd = 252 * r.mean(), r.std()
    dd = drawdown(r)
    mdd = -dd.min()
    down = np.sqrt((np.minimum(r, 0) ** 2).mean())
    ulcer = np.sqrt((dd ** 2).mean())
    e5, e1 = expected_shortfall(r, 0.05), expected_shortfall(r, 0.01)
    q5, q95 = np.quantile(r, 0.05), np.quantile(r, 0.95)
    k = max(int(np.ceil(0.05 * len(r))), 1)
    pos, neg = r[r > 0], r[r < 0]
    roll = pd.Series(r).rolling(40).sum().dropna()
    return dict(ann=ann, sharpe=np.sqrt(252) * r.mean() / sd if sd > 0 else np.nan,
                sortino=np.sqrt(252) * r.mean() / down if down > 0 else np.nan, calmar=ann / mdd if mdd > 0 else np.nan,
                mdd=mdd, ulcer=ulcer, es5=e5, es1=e1, starr=np.sqrt(252) * r.mean() / e5 if e5 > 0 else np.nan,
                tail=abs(q95) / abs(q5) if q5 != 0 else np.nan, rachev=np.sort(r)[::-1][:k].mean() / e5 if e5 > 0 else np.nan,
                roll40=(roll > 0).mean(), mpos=months_positive(r), win=(r > 0).mean(),
                payoff=pos.mean() / -neg.mean() if len(neg) and len(pos) else np.nan,
                omega=pos.sum() / -neg.sum() if len(neg) else np.nan, skew=skew(r), kurt=kurtosis(r, fisher=False),
                worst=-r.min(), dur=_longest(dd < 0), streak=_longest(r < 0), r2=r_squared(r),
                kelly=r.mean() / r.var() if r.var() > 0 else np.nan)
