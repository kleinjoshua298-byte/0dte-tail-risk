"""The five specialised risk ratios and the 1-100 composite score (paper §8).

The twelve standard fields (STARR, Kappa-3/4, tail ratio, gain-to-pain, Omega, Burke, Martin, rolling Sterling, recovery,
Treynor, R²) come from metrics.table_metrics. This module adds the five specialised fields and the score that ranks a
population of strategies on all of them.

Inputs are daily returns on capital (P&L / capital), annualised x252, as in metrics.py.

Specialised ratios
  ziemba        annualised Sortino (threshold 0) / (1 + max(0, -skew))
  kazemi        Omega at a per-day hurdle tau_t: sum(max(r - tau, 0)) / sum(max(tau - r, 0)). In the paper tau_t is that
                day's fill cost / capital ($1 per fill on the ETF roots, $5 on the index roots and NQ)
  shadow_martin annual return / shadow ulcer. The shadow ulcer is the RMS of the drawdown measured from each day's
                intraday LOW (previous close equity + the worst intraday mark of the day) to the running closed peak
  regime_dd     share of high-implied-move days spent under water / share of low-implied-move days under water. A day is
                high when its opening implied move is above the root's median
  trper         annual return / |IV skew slope|. The slope is the OLS slope of IV on log(K/S) over strikes with
                |log(K/S)| <= 2 %, taken at the strategy's entry minutes and averaged over traded days (skew_slope below)

Score
  Every field is turned into a percentile across the population (rank, ties averaged, missing -> 0.5). Three group means
  are re-ranked into percentiles: return (RETURN_FIELDS), efficiency (EFFICIENCY_FIELDS) and risk (RISK_FIELDS, high =
  more risk). Then
      score = 100 * return^0.45 * efficiency^0.30 * (1 - risk)^0.25
  with a linear penalty when risk > 0.8 (x (1 - 2.5 (risk - 0.8))). When train and holdout $/day are given, the score is
  multiplied by consistency(...) / 1.2 (full credit at holdout >= 102.5 % of train, a taper from 102.5 % down to 95 %, and
  a stretched-exponential penalty below 95 %). The train-only score omits that factor. The result is rounded and clipped
  to 1..100.

The score is relative: it depends on the population it is ranked in, not only on the strategy."""
import numpy as np
import pandas as pd

from .metrics import drawdown


# ----------------------------------------------------------------------------------------------- specialised ratios
def ziemba(r):
    r = np.asarray(r, float)
    dsd = np.sqrt((np.minimum(r, 0) ** 2).mean())
    if dsd <= 0:
        return np.nan
    return float((r.mean() * 252 / (dsd * np.sqrt(252))) / (1 + max(0.0, -pd.Series(r).skew())))


def kazemi(r, tau):
    """tau: scalar or per-day hurdle on the same scale as r."""
    r = np.asarray(r, float)
    tau = np.broadcast_to(np.asarray(tau, float), r.shape)
    dn = np.maximum(tau - r, 0).sum()
    return float(np.maximum(r - tau, 0).sum() / dn) if dn > 0 else np.nan


def shadow_drawdown(r, worst_mark):
    """Drawdown from each day's intraday low to the running closed peak. worst_mark: the day's worst intraday P&L mark on
    capital (<= 0 on a day that went red at any point); the day's close r also bounds it."""
    r = np.asarray(r, float)
    w = np.minimum(np.asarray(worst_mark, float), r)
    eq = np.cumsum(r)
    prev = np.r_[0.0, eq[:-1]]
    peak = np.maximum.accumulate(np.r_[0.0, eq])[:-1]
    return np.minimum(prev + w - peak, 0)


def shadow_ulcer(r, worst_mark):
    return float(np.sqrt((shadow_drawdown(r, worst_mark) ** 2).mean()))


def shadow_martin(r, worst_mark):
    u = shadow_ulcer(r, worst_mark)
    return float(np.mean(r) * 252 / u) if u > 0 else np.nan


def regime_dd(r, high):
    """high: boolean per day, True when the opening implied move is above its median."""
    under = drawdown(r) < 0
    high = np.asarray(high, bool)
    if not high.any() or high.all():
        return np.nan
    lo = under[~high].mean()
    return float(under[high].mean() / lo) if lo > 0 else np.nan


def skew_slope(log_moneyness, iv, band=0.02):
    """OLS slope of IV on log(K/S) inside |log(K/S)| <= band, for one chain snapshot."""
    k, v = np.asarray(log_moneyness, float), np.asarray(iv, float)
    m = np.isfinite(k) & np.isfinite(v) & (np.abs(k) <= band)
    k, v = k[m], v[m]
    n = len(k)
    den = n * (k ** 2).sum() - k.sum() ** 2
    return float((n * (k * v).sum() - k.sum() * v.sum()) / den) if n >= 2 and den != 0 else np.nan


def trper(r, slope):
    """slope: the average IV skew slope over the strategy's traded days (its absolute value is used)."""
    s = abs(slope)
    return float(np.mean(r) * 252 / s) if s > 0 else np.nan


def specialised_metrics(r, worst_mark, tau, high, slope):
    r = np.asarray(r, float)
    return dict(ziemba=ziemba(r), kazemi=kazemi(r, tau), shadow_ulcer=shadow_ulcer(r, worst_mark),
                shadow_martin=shadow_martin(r, worst_mark), regime_dd=regime_dd(r, high), trper=trper(r, slope),
                worst_intraday_loss=float(-np.min(np.minimum(np.asarray(worst_mark, float), r))))


# ----------------------------------------------------------------------------------------------------------- score
RETURN_FIELDS = ["ann_ret", "mar", "recovery", "usd_per_1k_margin_day"]
EFFICIENCY_FIELDS = ["sharpe", "starr", "kappa3", "kappa4", "tail", "gpr", "gpr_monthly", "omega", "burke", "martin",
                     "rolling_sterling_median", "rolling_sterling_p10", "treynor", "r2",
                     "trper", "ziemba", "shadow_martin", "kazemi"]
RISK_FIELDS = ["max_dd", "es5", "shadow_ulcer", "worst_intraday_loss", "underwater", "regime_dd"]
WEIGHTS = dict(ret=0.45, eff=0.30, safety=0.25)

_CONS_P = 1.5
_CONS_S = 0.10 / ((-np.log(0.95)) ** (1 / _CONS_P))


def consistency(usd_train, usd_holdout):
    """Train -> holdout $/day ratio q and the multiplier (1.2 at q >= 1.025, tapering to 1.0 at q = 0.95, then a
    stretched-exponential penalty below 0.95; 0 when training $/day <= 0)."""
    t, h = np.asarray(usd_train, float), np.asarray(usd_holdout, float)
    q = np.where(t > 0, h / np.where(t > 0, t, 1.0), 0.0)
    d = np.where(q < 0.95, 0.95 - q, 0.0)
    bonus = np.where(q >= 1.025, 0.2, np.where(q >= 0.95, 0.2 * (1 - ((q - 1.025) / 0.075) ** 2), 0.0))
    return q, np.exp(-(d / _CONS_S) ** _CONS_P) * (1 + bonus)


def score(D):
    """D: one row per strategy with every field in RETURN_FIELDS, EFFICIENCY_FIELDS and RISK_FIELDS (usd_per_1k_margin_day
    may instead be derived from usd_day and capital). Optional usd_train / usd_holdout add the consistency factor.
    Returns a copy with score, return_pct, efficiency_pct, safety_pct (and consistency_q / consistency_mult)."""
    D = D.copy()
    if "usd_per_1k_margin_day" not in D:
        D["usd_per_1k_margin_day"] = D.usd_day / D.capital * 1000
    pct = lambda col: D[col].replace([np.inf, -np.inf], np.nan).rank(pct=True).fillna(0.5)
    group = lambda cols: pd.concat([pct(c) for c in cols], axis=1).mean(axis=1).rank(pct=True)
    ret, eff, risk = group(RETURN_FIELDS), group(EFFICIENCY_FIELDS), group(RISK_FIELDS)
    sc = 100 * ret ** WEIGHTS["ret"] * eff ** WEIGHTS["eff"] * (1 - risk + 1e-9) ** WEIGHTS["safety"]
    sc = sc * np.where(risk > 0.8, 1 - 2.5 * (risk - 0.8), 1.0)
    if "usd_train" in D and "usd_holdout" in D:
        D["consistency_q"], D["consistency_mult"] = consistency(D.usd_train, D.usd_holdout)
        sc = sc * D.consistency_mult.to_numpy() / 1.2
    D["score"] = np.clip(np.round(sc), 1, 100).astype(int)
    D["return_pct"], D["efficiency_pct"], D["safety_pct"] = (100 * ret).round(), (100 * eff).round(), (100 * (1 - risk)).round()
    return D
