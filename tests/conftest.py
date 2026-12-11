import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

T_DAY = 1 / 252
NMIN = 390


def bs(S, K, T, vol, call):
    """Independent Black-Scholes reference (r = 0)."""
    S, K = np.asarray(S, float), np.asarray(K, float)
    sq = vol * np.sqrt(T)
    d1 = (np.log(S / K) + 0.5 * sq ** 2) / sq
    c = S * norm.cdf(d1) - K * norm.cdf(d1 - sq)
    return np.where(call, c, c - S + K)


@pytest.fixture
def make_panel():
    """Synthetic chain {(strike, call): rows bid, ask[, bid size, ask size]} priced by Black-Scholes at a known spot and vol."""
    def build(S=20000.0, vol=0.20, strikes=None, half_spread=0.25, size=None):
        strikes = strikes if strikes is not None else np.arange(S - 600, S + 601, 25.0)
        T = np.maximum(NMIN - np.arange(NMIN), 1) / NMIN * T_DAY
        P = {}
        for K in strikes:
            for call in (True, False):
                mid = bs(S, K, T, vol, call)
                rows = [np.maximum(mid - half_spread, 0.0), mid + half_spread]
                if size is not None:
                    rows += [np.full(NMIN, float(size)), np.full(NMIN, float(size))]
                P[(float(K), call)] = np.vstack(rows)
        return P
    return build
