import numpy as np
import pandas as pd
import pytest

from zdte import stress as ST

CFG = {"stress": {"windows": {"a": 131, "b": 217}, "ks": [0.6, 0.9], "eras": [["e1", "2024", "2024"]], "min_bars": 380}}


def straddle(S, K, T, v):
    from scipy.stats import norm
    sq = v * np.sqrt(T); d1 = (np.log(S / K) + 0.5 * sq * sq) / sq; d2 = d1 - sq
    return S * norm.cdf(d1) - K * norm.cdf(d2) + K * norm.cdf(-d2) - S * norm.cdf(-d1)


def test_straddle_iv_inverts():
    assert ST.straddle_iv(straddle(101.0, 100.0, 3 / 365, 0.27), 101.0, 100.0, 3 / 365) == pytest.approx(0.27, abs=1e-9)
    assert np.isnan(ST.straddle_iv(1e-9, 100.0, 100.0, 3 / 365))


def test_rth_minutes_handles_dst():
    utc = lambda day, minutes: pd.Timestamp(day, tz="UTC") + pd.Timedelta(minutes=minutes)   # noqa: E731
    ts = pd.DatetimeIndex([utc("2024-03-08", 870), utc("2024-03-08", 1260), utc("2024-03-11", 810), utc("2024-03-11", 1199), utc("2024-03-11", 1200)])
    b = pd.DataFrame({"timestamp": ts, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0})
    r = ST.rth_minutes(b)
    assert r.m.tolist() == [0, 0, 389]


def test_first_hit_and_gap():
    assert ST.first_hit(np.array([0.1, 0.5, 1.2]), np.array([0.0, 0.4, 0.6]), 1.0) == (True, False)
    assert ST.first_hit(np.array([0.1, 1.3]), np.array([0.0, 1.1]), 1.0) == (True, True)
    assert ST.first_hit(np.array([0.1, 0.2]), np.array([0.0, 0.1]), 1.0) == (False, False)


def day_path(drift_after, minute, iv, n=390, base=100.0):
    s = iv * np.sqrt((390 - minute) / 390 / 252)
    close = np.full(n, base)
    close[minute:] = base * np.exp(np.linspace(0, drift_after * s, n - minute))
    op = np.r_[base, close[:-1]]
    return pd.DataFrame({"open": op, "high": np.maximum(op, close), "low": np.minimum(op, close), "close": close})


def test_window_outcome_units():
    g = day_path(0.8, 131, 0.2)
    r = ST.window_outcome(g, 0.2, 131, (0.6, 0.9))
    assert r["z"] == pytest.approx(0.8, abs=1e-9)
    assert r["upx"] == pytest.approx(0.8, abs=1e-9) and r["dnx"] == pytest.approx(0.0, abs=1e-12)
    assert r["k0.6_stops"] == 1 and r["k0.9_stops"] == 0


def test_rv20_is_causal():
    d = pd.bdate_range("2024-01-02", periods=30)
    b = pd.DataFrame({"date": d, "close": 100 * np.exp(np.cumsum(np.r_[0, np.full(29, 0.01)]))})
    r = ST.rv20(b)
    assert np.isnan(r.iloc[20]) and r.iloc[21] == pytest.approx(0.0, abs=1e-12)
    b2 = b.copy(); b2.loc[29, "close"] *= 1.5
    assert ST.rv20(b2).iloc[29] == pytest.approx(r.iloc[29])


def test_breakeven_and_outcome_table():
    assert ST.breakeven(40.0, -120.0) == pytest.approx(0.25)
    assert ST.breakeven(40.0, -110.0) == pytest.approx(40 / (40 + 110))
    D = pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]),
                      "a_upx": [0.1, 2.0, 2.0, 0.2], "a_dnx": [0.1, 0.1, 2.0, 0.3]})
    T = ST.outcome_table(D, "a", 1.5, [("p", "2024-01-01", "2024-12-31")], 40.0, -110.0).iloc[0]
    assert (T.none, T.one, T.both) == (0.5, 0.25, 0.25)
    assert T.legs == pytest.approx(0.375) and T.usd == pytest.approx(0.5 * 80 + 0.25 * -70 + 0.25 * -220)


def test_calibrate_k_reaches_target():
    rng = np.random.default_rng(5)
    D = pd.DataFrame({"a_upx": np.abs(rng.standard_normal(4000)), "a_dnx": np.abs(rng.standard_normal(4000))})
    k = ST.calibrate_k(D, "a", 0.1)
    assert ST.stop_share(D, "a", k) == pytest.approx(0.1, abs=0.003)


def chain_year(tmp_path, days, spot, iv_placeholder=False):
    rows = []
    for i, d in enumerate(days):
        exp = days[i + 1] if i + 1 < len(days) else "2024-12-20"
        for K in (spot - 1, spot, spot + 1):
            for t in ("call", "put"):
                rows.append(dict(date=d, expiration=exp, strike=K, type=t, implied_volatility=0.01 if iv_placeholder else 0.2 + 0.01 * (K - spot),
                                 bid=1.0, ask=1.2))
    f = tmp_path / "options_2024.parquet"
    pd.DataFrame(rows).to_parquet(f)
    return f


def test_prior_close_iv_picks_atm_next_session(tmp_path):
    days = ["2024-01-02", "2024-01-03", "2024-01-04"]
    f = chain_year(tmp_path, days, 100.0)
    U = pd.DataFrame({"date": days, "close": [100.2, 100.0, 99.0]})
    iv = ST.prior_close_iv([str(f)], U)
    assert iv.date.dt.strftime("%Y-%m-%d").tolist() == ["2024-01-03", "2024-01-04"]
    assert iv.iv.tolist() == pytest.approx([0.2, 0.2]) and (iv.src == "next-day").all()


def test_prior_close_iv_recomputes_placeholder(tmp_path):
    days = ["2024-01-02", "2024-01-03"]
    f = chain_year(tmp_path, days, 100.0, iv_placeholder=True)
    iv = ST.prior_close_iv([str(f)], pd.DataFrame({"date": days, "close": [100.0, 100.0]}))
    assert len(iv) == 1
    assert iv.iv.iloc[0] == pytest.approx(ST.straddle_iv(2.2, 100.0, 100.0, 24.0 / 8760))


def test_simulate_days_end_to_end():
    dates = pd.bdate_range("2024-01-02", periods=26)
    rng = np.random.default_rng(2)
    parts = []
    for i, d in enumerate(dates):
        g = day_path(rng.normal(0, 1.2), 131, 0.2, base=100 * np.exp(0.01 * rng.standard_normal()))
        g["m"] = np.arange(390); g["date"] = d; parts.append(g)
    bars = pd.concat(parts, ignore_index=True)
    iv = pd.DataFrame({"date": dates, "iv": 0.2})
    D, q = ST.simulate_days(bars, iv, CFG)
    assert len(D) == 26 - 21 and (D.era == "e1").all()
    assert set(D.columns) >= {"a_z", "b_upx", "a_k0.6_stops", "b_k0.9_gaps", "ratio", "bucket"}
    S = ST.summarize(D, CFG)
    assert {"all", "e1"} <= set(S.era) and (S.n > 0).all()
