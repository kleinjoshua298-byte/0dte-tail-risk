"""Black-Scholes (r = 0, no dividends), implied volatility, delta and the put-call-parity spot for 0DTE options.

Time to expiry is minutes left in the regular session / (390 x 252) years. A chain is a dict {(strike, is_call): array}
whose row 0 is the bid and row 1 the ask per session minute (see quotes.chain_from_quotes)."""
import numpy as np
import pandas as pd
from scipy.stats import norm

MINUTES = 390


def year_fraction(minute):
    """Years left at a session minute (0 = 09:30), at least one minute."""
    return np.maximum(MINUTES - np.asarray(minute), 1) / MINUTES / 252


def bs_price(S, K, T, vol, call):
    """Price and delta."""
    S, K = np.asarray(S, float), np.asarray(K, float)
    sq = vol * np.sqrt(T)
    d1 = (np.log(S / K) + 0.5 * sq ** 2) / sq
    c = S * norm.cdf(d1) - K * norm.cdf(d1 - sq)
    return np.where(call, c, c - S + K), np.where(call, norm.cdf(d1), norm.cdf(d1) - 1)


def implied_vol(price, S, K, T, call, lo=1e-3, hi=8.0, iterations=50, nan_at_intrinsic=True):
    """Bisection (vega vanishes on deep out-of-the-money 0DTE options, where Newton steps diverge). With nan_at_intrinsic, a price
    within 1e-4 of intrinsic value has no implied vol and returns NaN."""
    price = np.asarray(price, float)
    a, b = np.full(price.shape, lo), np.full(price.shape, hi)
    for _ in range(iterations):
        v = 0.5 * (a + b)
        above = bs_price(S, K, T, v, call)[0] > price
        b, a = np.where(above, v, b), np.where(above, a, v)
    iv = 0.5 * (a + b)
    if nan_at_intrinsic:
        intrinsic = np.where(call, np.maximum(np.asarray(S) - K, 0), np.maximum(K - np.asarray(S), 0))
        iv = np.where(price <= intrinsic + 1e-4, np.nan, iv)
    return iv


def iv_and_delta(mid, S, K, T, call):
    """Implied vol (bisection on [0.001, 5]) and delta, as the strike picker uses them."""
    iv = implied_vol(mid, S, K, T, call, hi=5.0, nan_at_intrinsic=False)
    return iv, bs_price(S, K, T, iv, call)[1]


def parity_spot(chain, minute, pairs=5, min_pairs=3):
    """Spot at one minute: S = C_mid - P_mid + K for every strike quoted on both sides, median over the `pairs` whose implied spot is
    nearest their strike. NaN with fewer than `min_pairs` usable pairs."""
    v = []
    for (k, c) in chain:
        if not c or (k, False) not in chain:
            continue
        cb, ca = chain[(k, True)][0][minute], chain[(k, True)][1][minute]
        pb, pa = chain[(k, False)][0][minute], chain[(k, False)][1][minute]
        if np.isfinite([cb, ca, pb, pa]).all() and ca > 0 and pa > 0:
            v.append((k, (cb + ca) / 2 - (pb + pa) / 2 + k))
    if len(v) < min_pairs:
        return np.nan
    v = np.array(v)
    near = np.argsort(np.abs(v[:, 1] - v[:, 0]))[:pairs]
    return float(np.median(v[near, 1]))


def parity_spot_path(strikes, is_call, bid, ask, pairs=3):
    """Spot for every minute from matrices (contracts x minutes): median of the `pairs` strikes with the smallest |C_mid - P_mid|;
    gaps forward- then back-filled."""
    strikes, is_call = np.asarray(strikes, float), np.asarray(is_call, bool)
    calls = {k: i for i, (k, c) in enumerate(zip(strikes, is_call)) if c}
    pr = [(calls[k], i, k) for i, (k, c) in enumerate(zip(strikes, is_call)) if not c and k in calls]
    ci, pi, kk = (np.array(x) for x in zip(*pr))
    cm, pm = 0.5 * (bid[ci] + ask[ci]), 0.5 * (bid[pi] + ask[pi])
    diff, s_k = np.abs(cm - pm), cm - pm + kk[:, None]
    out = np.full(bid.shape[1], np.nan)
    for m in range(bid.shape[1]):
        ok = np.isfinite(diff[:, m])
        if ok.any():
            idx = np.flatnonzero(ok)[np.argsort(diff[ok, m])[:pairs]]
            out[m] = np.median(s_k[idx, m])
    return pd.Series(out).ffill().bfill().to_numpy()
