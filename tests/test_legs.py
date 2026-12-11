import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from conftest import NMIN, T_DAY
from zdte import legs as L
from zdte import quotes as Q

FEE = 1.30
TARGETS = (0.06, 0.12, 0.22)


def path(b0=2.0, a0=2.2):
    return np.full(NMIN, b0), np.full(NMIN, a0)


def test_pick_strikes_nearest_target(make_panel):
    S, m = 20000.0, 137
    P = make_panel(S=S, strikes=np.arange(19000.0, 21001.0, 5.0), half_spread=0.10)
    out = L.pick_strikes(P, m, S, TARGETS)
    T = (NMIN - m) / NMIN * T_DAY
    for (call, target), K in out.items():
        assert (K > S) if call else (K < S)
        ks = np.array([k for (k, c) in P if c == call and ((k > S) if call else (k < S))])
        sq = 0.20 * np.sqrt(T)
        d1 = (np.log(S / ks) + 0.5 * sq ** 2) / sq
        d = np.abs(norm.cdf(d1) if call else norm.cdf(d1) - 1)
        assert abs(K - ks[np.argmin(np.abs(d - target))]) <= 5.0
    assert {t for (_, t) in out} == set(TARGETS)


def test_pick_strikes_skips_zero_bids(make_panel):
    S = 20000.0
    P = make_panel(S=S, strikes=np.arange(19500.0, 20501.0, 25.0))
    for (k, c) in list(P):
        if c and k > S:
            P[(k, c)] = np.vstack([np.zeros(NMIN), P[(k, c)][1]])
    out = L.pick_strikes(P, 137, S, TARGETS)
    assert not any(c for (c, _) in out) and any(not c for (c, _) in out)


def test_expires_worthless():
    b, a = path()
    assert L.naked_leg(b, a, 13, 20000.0, 20500.0, True, (2.0,), FEE)[2.0] == pytest.approx(200 - FEE)


def test_settles_in_the_money():
    b, a = path()
    assert L.naked_leg(b, a, 13, 20501.5, 20500.0, True, (2.0,), 4.25)[2.0] == pytest.approx(50 - 2 * 4.25)


def test_stop_fills_at_first_trigger_ask():
    b, a = path()
    b[50:], a[50:] = 3.9, 4.1
    b[60:], a[60:] = 9.9, 10.1
    assert L.naked_leg(b, a, 13, 21000.0, 20500.0, True, (2.0,), FEE)[2.0] == pytest.approx((2.0 - 4.1) * 100 - 2 * FEE)
    assert L.quote_stop(b, a, 13, 2.0, 2.0) == (50, 4.1)


def test_insane_quote_and_pre_entry_ignored():
    b, a = path()
    b[50:55], a[50:55] = 0.05, 20.0
    b[:13], a[:13] = 9.9, 10.1
    assert L.naked_leg(b, a, 13, 20000.0, 20500.0, True, (2.0,), FEE)[2.0] == pytest.approx(200 - FEE)


def test_stop_levels_independent():
    b, a = path()
    b[30:], a[30:] = 4.9, 5.1
    r = L.naked_leg(b, a, 13, 20000.0, 20500.0, True, (2.0, 3.0, 4.0), FEE)
    assert r[2.0] == pytest.approx((2.0 - 5.1) * 100 - 2 * FEE)
    assert r[3.0] == r[4.0] == pytest.approx(200 - FEE)


def et(hh, mm, ss=0):
    return pd.Timestamp(f"2025-03-14 {hh:02d}:{mm:02d}:{ss:02d}", tz="America/New_York")


@pytest.fixture
def tape():
    rows = [(et(9, 56, 30), 2.00, 2.10, "valid"), (et(10, 5), 1.95, 2.05, "valid"), (et(10, 6), 1.00, 4.00, "valid"),
            (et(10, 7), 3.00, 3.10, "stale"), (et(10, 8), 3.05, 3.15, "valid")]
    t = pd.DataFrame(rows, columns=["ts", "bid", "ask", "quote_state"]).assign(strike=510.0, right="CALL")
    return Q.clean_tape(t.assign(ts=t.ts.dt.tz_convert("UTC")))


def test_tape_stops(tape):
    legs = pd.DataFrame({"m": [27], "strike": [510.0], "call": [True], "bid": [1.00]})
    out = L.tape_stops(tape, legs, (2.0, 3.0, 4.0))
    assert out[(27, 510.0, True, 2.0)] == (pytest.approx(35 * 60), 2.05)
    assert out[(27, 510.0, True, 3.0)] == (pytest.approx(38 * 60), 3.15)
    s4, p4 = out[(27, 510.0, True, 4.0)]
    assert s4 == -1.0 and np.isnan(p4)
    none = L.tape_stops(tape, legs.assign(strike=999.0), (2.0,))
    assert all(v[0] == -1.0 for v in none.values())


def test_earliest_stop():
    assert L.earliest_stop((-1.0, np.nan), (40, 2.5)) == (2400.0, 2.5)
    assert L.earliest_stop((2350.0, 2.4), (40, 2.5)) == (2350.0, 2.4)
    assert L.earliest_stop((2500.0, 2.4), (40, 2.5)) == (2400.0, 2.5)
    assert L.stop_minute(2401.0) == 41 and L.stop_minute(1e9) == NMIN - 1


def test_naked_exit_physical_close():
    assert L.naked_exit_pnl(1.0, 600.0, 2.1, 0.0, 0.65, True) == pytest.approx((1.0 - 2.1) * 100 - 1.3)
    assert L.naked_exit_pnl(1.0, -1, np.nan, 0.0, 0.65, True, distance=0.4, close_ask=0.30) == pytest.approx(70 - 1.3)
    assert L.naked_exit_pnl(1.0, -1, np.nan, 0.5, 0.65, True, distance=-0.5, close_ask=0.45) == pytest.approx(50 - 1.3)
    assert L.naked_exit_pnl(1.0, -1, np.nan, 0.5, 0.65, True, distance=-0.5) == pytest.approx(45 - 1.3)
    assert L.naked_exit_pnl(1.0, -1, np.nan, 0.5, 1.30, False, distance=-0.5) == pytest.approx(50 - 1.30)
    assert L.naked_exit_pnl(1.0, -1, np.nan, 0.0, 0.65, True, distance=3.0) == pytest.approx(100 - 0.65)


def test_spread_leg():
    wb = np.full(NMIN, 0.20)
    wb[41] = np.nan
    stopped = L.spread_leg(1.0, 0.30, 500.0, 495.0, False, 490.0, 2400.0, 2.05, wb, 0.65)
    assert stopped == pytest.approx((1.0 - 2.05) * 100 - 1.3 + (0.20 - 0.30) * 100 - 1.3)
    unquoted = L.spread_leg(1.0, 0.30, 500.0, 495.0, False, 490.0, 2401.0, 2.05, wb, 0.65)
    assert unquoted == pytest.approx((1.0 - 2.05) * 100 - 1.3 - 30 - 1.3)
    through = L.spread_leg(1.0, 0.30, 500.0, 495.0, False, 490.0, -1, np.nan, wb, 0.65)
    assert through == pytest.approx((1.0 - 10) * 100 - 1.3 + (5 - 0.30) * 100 - 1.3)
    worthless = L.spread_leg(1.0, 0.30, 500.0, 495.0, False, 510.0, -1, np.nan, wb, 0.65)
    assert worthless == pytest.approx(100 - 0.65 - 30 - 0.65)


def test_wings():
    ks = np.arange(480.0, 521.0, 1.0)
    assert L.wing_by_points(500.0, True, 3) == 503.0 and L.wing_by_points(500.0, False, 3) == 497.0
    assert L.wing_by_percent(ks, 505.0, True, 1.0, 500.0) == 510.0
    assert L.wing_by_percent(ks, 495.0, False, 1.0, 500.0) == 490.0
    asks = np.maximum(0.01, (520.0 - ks) * 0.1)
    assert L.wing_by_price(ks, asks, 505.0, True, 1.0) == 510.0
    assert L.wing_by_price(ks[::-1], (ks[::-1] - 480.0) * 0.1, 495.0, False, 0.5) == 485.0
    assert np.isnan(L.wing_by_price(ks, asks, 505.0, True, 0.0))
    d = np.abs(np.linspace(0.9, 0.01, len(ks)))
    w = L.wing_by_delta(ks, d, 500.0, True, 0.30)
    assert w > 500.0 and abs(d[ks == w][0] - 0.30) <= 0.03


def test_mark_curve():
    samples = np.arange(0, NMIN, 5)
    ask = np.full(NMIN, 1.5)
    c = L.mark_curve(samples, 10, 100, 1.0, ask, -60.0, 0.65)
    assert c[0] == 0 and c[2] == pytest.approx(-50 - 1.3) and c[20] == -60.0
    wb = np.full(NMIN, 0.1)
    c2 = L.mark_curve(samples, 10, 100, 1.0, ask, -60.0, 0.65, wing_bid=wb, wing_ask=0.2)
    assert c2[2] == pytest.approx(-50 - 10 - 2.6)
