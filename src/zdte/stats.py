"""Selection and overfitting statistics on daily P&L (paper §6).

Arrays are sessions x strategies. Sharpe ratios are annualised (x sqrt 252) with the population standard deviation."""
import itertools

import numpy as np
from scipy.stats import norm

EULER_GAMMA = 0.5772156649


def sharpe(x, axis=0):
    x = np.asarray(x, float)
    sd = x.std(axis=axis)
    return np.where(sd > 0, x.mean(axis=axis) / np.where(sd > 0, sd, 1) * np.sqrt(252), np.nan)


def psr(sr, sr0, t, skew, kurt):
    """Probabilistic Sharpe ratio. sr, sr0 per period (not annualised); kurt is raw (normal = 3)."""
    return norm.cdf((sr - sr0) * np.sqrt(t - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2))


def expected_max(n):
    """Expected maximum of n independent standard normals (the DSR benchmark)."""
    return (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * np.e))


def dsr(X):
    """Deflated Sharpe ratio of every column of X, with N = number of columns (paper eq. 4)."""
    X = np.asarray(X, float)
    mu, sd = X.mean(0), X.std(0)
    sr = mu / sd
    sr0 = np.sqrt(sr.var(ddof=1)) * expected_max(X.shape[1])
    skew = ((X - mu) ** 3).mean(0) / sd ** 3
    kurt = ((X - mu) ** 4).mean(0) / sd ** 4
    return psr(sr, sr0, X.shape[0], skew, kurt)


def null_best_sharpe(X, draws=2000, seed=7):
    """Zero-edge search distribution: best annualised Sharpe across columns after de-meaning every column and
    resampling whole sessions with replacement. Returns one maximum per draw."""
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    Z = X - X.mean(0)
    T = len(Z)
    return np.array([np.nanmax(sharpe(Z[rng.integers(0, T, T)])) for _ in range(draws)])


def simulated_dsr(X, draws=2000, seed=7):
    """Share of zero-edge draws whose best Sharpe stays below each column's own Sharpe. Returns (values, null maxima)."""
    mx = np.sort(null_best_sharpe(X, draws, seed))
    return np.searchsorted(mx, sharpe(X), side="left") / len(mx), mx


def pbo(M, metric="sharpe", blocks=16):
    """CSCV probability of backtest overfitting (Bailey et al. 2017): all C(blocks, blocks/2) splits, the in-sample best
    column ranked out of sample by `metric` ('sharpe' or 'mean'); ties take the average rank."""
    M = np.asarray(M, float)
    T, N = M.shape
    T -= T % blocks
    parts = np.array_split(np.arange(T), blocks)
    sums = np.stack([M[b].sum(0) for b in parts])
    sq = np.stack([(M[b] ** 2).sum(0) for b in parts])
    L = len(parts[0])

    def score(ks):
        n = L * len(ks)
        mu = sums[list(ks)].sum(0) / n
        if metric == "mean":
            return mu
        return mu / np.sqrt(np.maximum(sq[list(ks)].sum(0) / n - mu ** 2, 1e-18))

    logits = []
    for J in itertools.combinations(range(blocks), blocks // 2):
        a, b = score(J), score([k for k in range(blocks) if k not in J])
        best = int(np.argmax(a))
        rank = (b < b[best]).sum() + 1 + 0.5 * ((b == b[best]).sum() - 1)
        w = rank / (N + 1)
        logits.append(np.log(w / (1 - w)))
    return float((np.array(logits) <= 0).mean())
