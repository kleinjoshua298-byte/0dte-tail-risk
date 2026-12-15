import numpy as np
import pandas as pd
import pytest

from conftest import NMIN, bs
from zdte import hedge as H
from zdte import pricing as PR


def make_tape(price=lambda s: 20000.0 + 0 * s, step=1.0, size=2.0):
    sec = np.arange(-30, NMIN * 60 + 30, step)
    ts = pd.Timestamp("2025-03-14 09:30", tz="America/New_York") + pd.to_timedelta(sec, unit="s")
    return H.FuturesTape(ts, price(sec), np.full(len(sec), size))


def test_tape_order_does_not_matter():
    sec = np.arange(-30, NMIN * 60 + 30, 1.0)
    ts = pd.Timestamp("2025-03-14 09:30", tz="America/New_York") + pd.to_timedelta(sec, unit="s")
    px = 100.0 + sec / 60.0
    a = H.FuturesTape(ts, px, np.full(len(sec), 2.0))
    o = np.random.default_rng(5).permutation(len(sec))
    b = H.FuturesTape(ts[o], px[o], np.full(len(sec), 2.0))
    np.testing.assert_array_equal(a.last, b.last)
    assert a.fill(17, 3.0) == b.fill(17, 3.0)


def test_tape_last_and_fill():
    tp = make_tape(lambda s: 100.0 + s / 60.0)
    assert tp.ok
    assert tp.last[0] == pytest.approx(100.0) and tp.last[10] == pytest.approx(110.0)
    px, part = tp.fill(10, 2.0)
    assert px == pytest.approx(100.0 + 601 / 60, abs=0.05)
    assert 0 < part <= 1


def test_hedge_pnl_flat_market_pays_costs():
    tp = make_tape()
    Hpos = np.zeros(NMIN)
    Hpos[100:200] = 2.0
    bar, tape, traded, mp = H.hedge_pnl(Hpos, tp, np.zeros(NMIN, bool), 1.0, 20.0)
    assert traded == 4.0
    assert bar == pytest.approx(-4 * 0.25 * 20 - 4 * 2.20)
    assert tape == pytest.approx(bar)
    micro = H.hedge_pnl(Hpos / 10, tp, np.zeros(NMIN, bool), 0.1, 20.0)
    assert micro[2] == pytest.approx(0.4) and micro[0] == pytest.approx(-0.4 * 0.25 * 20 - 0.4 * 6.20)


def test_hedge_pnl_gains_on_trend():
    tp = make_tape(lambda s: 20000.0 + s / 10.0)
    Hpos = np.zeros(NMIN)
    Hpos[60:300] = 1.0
    bar = H.hedge_pnl(Hpos, tp, np.zeros(NMIN, bool), 1.0, 20.0)[0]
    assert bar == pytest.approx((240 * 6.0 - 2 * 0.25) * 20 - 2 * 2.20)


def test_underlying_from_future():
    fut = np.full(NMIN, 20100.0)
    par = np.full(NMIN, 20000.0)
    par[5] = np.nan
    assert H.underlying_from_future(par, fut) == pytest.approx(par[0] * np.ones(NMIN))


def test_sticky_strike_recovers_delta_and_carries_iv():
    S, K = 20000.0, 20300.0
    T = PR.year_fraction(np.arange(NMIN))
    mid = bs(S, K, T, 0.25, True)
    bid, ask = mid - 0.05, mid + 0.05
    fresh = np.ones(NMIN, bool)
    fresh[100:110] = False
    under = np.full(NMIN, S)
    under[100:110] = S + 50
    delta, px, sn, stale = H.sticky_strike(bid, ask, fresh, under, K, True, 0.25)
    assert stale[101:110].all() and not stale[100] and not sn[101:110].any()
    want = PR.bs_price(S, K, T[:100], 0.25, True)[1]
    ok = mid[:100] > 0.2
    assert delta[:100][ok] == pytest.approx(want[ok], abs=1e-4)
    assert px[105] == pytest.approx(PR.bs_price(S + 50, K, T[105], 0.25, True)[0], rel=1e-3)


def test_loss_share_and_weights():
    ls = H.loss_share(np.array([1.0, 1.5, 2.0, 3.0, np.nan]), 1.0, 2.0)
    assert ls.tolist() == [0.0, 0.5, 1.0, 1.0, 0.0]
    o = np.array([[True, True, False], [True, False, False]])
    stuck = np.array([[False, True, False], [False, False, False]])
    ins = np.array([[False, False, False], [True, False, False]])
    cri = np.array([True, False, False])
    assert H.hedge_weights("dh", o).tolist() == [[1, 1, 0], [1, 0, 0]]
    assert H.hedge_weights("cb_leg", o, stuck, ins).tolist() == [[0, 1, 0], [1, 0, 0]]
    assert H.hedge_weights("cb_all", o, stuck, ins, cri).tolist() == [[1, 1, 0], [1, 0, 0]]
    w = H.hedge_weights("exp", o, loss=np.full((2, 3), 0.5))
    assert w[0, 0] == pytest.approx(np.expm1(1.5) / np.expm1(3.0)) and w[0, 2] == 0


def test_hedge_contracts_and_beta():
    dd = np.array([[1e6] * 3, [-4e5] * 3])
    h = H.hedge_contracts(dd, np.ones((2, 3)), 1.0, 20.0, np.full(3, 20000.0))
    assert h == pytest.approx(np.full(3, 6e5 / 4e5))
    rng = np.random.default_rng(0)
    rows = []
    for d in range(30):
        b = 5000 * np.exp(np.cumsum(rng.normal(0, 1e-3, NMIN)))
        a = 20000 * (b / b[0]) ** 2
        rows.append(H.day_covariance(a, b))
    daily = pd.DataFrame(rows, columns=["c", "va", "vb"])
    beta = H.trailing_beta(daily)
    assert np.isnan(beta.iloc[:5]).all() and beta.iloc[25] == pytest.approx(2.0, rel=1e-9)
