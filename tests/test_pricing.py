import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from conftest import NMIN, T_DAY, bs
from zdte import pricing as PR

S = 500.0
T = 200 / 390 * T_DAY


def test_year_fraction():
    assert PR.year_fraction(0) == pytest.approx(T_DAY)
    assert PR.year_fraction(389) == PR.year_fraction(400) == pytest.approx(T_DAY / NMIN)


def test_bs_price_matches_reference():
    K = np.array([480.0, 500.0, 520.0])
    for call in (True, False):
        got, _ = PR.bs_price(S, K, T, 0.25, np.full(3, call))
        assert got == pytest.approx(bs(S, K, T, 0.25, call), rel=1e-9)


def test_put_call_parity():
    K = np.linspace(450, 550, 21)
    c, dc = PR.bs_price(S, K, T, 0.3, np.ones(21, bool))
    p, dp = PR.bs_price(S, K, T, 0.3, np.zeros(21, bool))
    assert c - p == pytest.approx(S - K, abs=1e-9)
    assert dc - dp == pytest.approx(np.ones(21), abs=1e-12)


@pytest.mark.parametrize("vol", [0.08, 0.20, 0.60, 1.50])
@pytest.mark.parametrize("K,call", [(480.0, False), (495.0, False), (505.0, True), (530.0, True)])
def test_implied_vol_round_trip(vol, K, call):
    price = bs(S, K, T, vol, call)
    iv = PR.implied_vol(np.array([price]), S, np.array([K]), T, np.array([call]))[0]
    if price <= 1e-4:
        assert np.isnan(iv)
    else:
        assert iv == pytest.approx(vol, rel=1e-4)


def test_implied_vol_nan_at_intrinsic():
    iv = PR.implied_vol(np.array([20.0, 19.0]), S, np.array([480.0, 480.0]), T, np.array([True, True]))
    assert np.isnan(iv).all()


@pytest.mark.parametrize("vol", [0.10, 0.35, 0.90])
def test_iv_and_delta(vol):
    K = np.array([19500.0, 19800.0, 20200.0, 20500.0])
    call = np.array([False, False, True, True])
    mid = bs(20000.0, K, T, vol, call)
    iv, delta = PR.iv_and_delta(mid, 20000.0, K, T, call)
    assert iv == pytest.approx(np.full(4, vol), rel=1e-4)
    sq = vol * np.sqrt(T)
    d1 = (np.log(20000.0 / K) + 0.5 * sq ** 2) / sq
    assert delta == pytest.approx(np.where(call, norm.cdf(d1), norm.cdf(d1) - 1), abs=1e-5)


def test_delta_monotone():
    K = np.linspace(19000, 21000, 41)
    for call in (True, False):
        mid = bs(20000.0, K, T, 0.2, call)
        ok = mid > 0.01
        _, d = PR.iv_and_delta(mid[ok], 20000.0, K[ok], T, np.full(ok.sum(), call))
        assert ((d > 0) & (d < 1)).all() if call else ((d < 0) & (d > -1)).all()
        assert np.all(np.diff(d) <= 1e-9)


def test_parity_spot(make_panel):
    P = make_panel(S=20000.0)
    for m in (0, 60, 200, 389):
        assert PR.parity_spot(P, m) == pytest.approx(20000.0, abs=1e-6)


def test_parity_spot_needs_three_pairs(make_panel):
    assert np.isnan(PR.parity_spot(make_panel(strikes=np.array([19975.0, 20025.0])), 100))


def test_parity_spot_ignores_unpaired(make_panel):
    P = make_panel()
    P[(30000.0, True)] = np.vstack([np.full(NMIN, 5.0), np.full(NMIN, 6.0)])
    assert PR.parity_spot(P, 100) == pytest.approx(20000.0, abs=1e-6)


def test_parity_spot_path_fills_gaps():
    strikes = np.arange(490.0, 511.0, 1.0)
    K = np.r_[strikes, strikes]
    call = np.r_[np.ones(len(strikes), bool), np.zeros(len(strikes), bool)]
    Tm = np.maximum(NMIN - np.arange(NMIN), 1) / NMIN * T_DAY
    mid = np.array([bs(S, k, Tm, 0.2, c) for k, c in zip(K, call)])
    Bq, Aq = mid - 0.01, mid + 0.01
    Bq[:, 100:110] = np.nan
    Aq[:, 100:110] = np.nan
    spot = PR.parity_spot_path(K, call, Bq, Aq)
    assert spot.shape == (NMIN,)
    assert spot == pytest.approx(np.full(NMIN, S), abs=1e-6)
