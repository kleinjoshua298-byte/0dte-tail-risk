import os

import numpy as np
import pandas as pd
import pytest

from zdte import day_rules as DR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = {
    "size": {"minute": 7, "rv_window": 9, "rv_min_periods": 4, "z_window": 40, "z_min_periods": 25, "slope": 0.3, "clip": [0.6, 1.4], "round": 3},
    "tilt": {"windows": {"w2": 52, "w3": 170}, "threatened": 0.8, "other": 1.2},
    "fomc": {"exempt_windows": ["w1"]},
}


def synth(n=160, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    rv = 0.008 * np.exp(0.3 * rng.standard_normal(n))
    rows = []
    for i, d in enumerate(dates):
        for m in (7, 52, 170):
            rows.append(dict(date=d, m=m, S=100.0, straddle=100 * 0.798 * rv[i] * np.exp(0.2 * rng.standard_normal()), ret_sofar=rng.normal(0, 0.004)))
    return pd.DataFrame(rows), pd.DataFrame({"date": dates, "rv_day": rv}), dates


def test_example_config_has_every_key():
    cfg = DR.load_config(os.path.join(ROOT, "config", "rules.example.yaml"))
    for sec, keys in CFG.items():
        assert set(keys) <= set(cfg[sec])
    e, d, dates = synth()
    R = DR.rule_inputs(e, d, cfg, dates, DR.load_fomc(os.path.join(ROOT, "config", "fomc_dates.csv")))
    assert len(R.size) == len(dates)


def test_size_neutral_in_warmup_clipped_and_causal():
    e, d, dates = synth()
    R = DR.rule_inputs(e, d, CFG, dates)
    assert (R.size[:CFG["size"]["z_min_periods"]] == 1.0).all()
    assert R.size.min() >= 0.6 and R.size.max() <= 1.4
    e2 = e.copy(); late = e2.date >= dates[115]
    e2.loc[late, "straddle"] *= 3.0
    R2 = DR.rule_inputs(e2, d, CFG, dates)
    np.testing.assert_array_equal(R.size[:115], R2.size[:115])


def test_rich_day_sizes_down():
    e, d, dates = synth()
    t = dates[130]
    e.loc[(e.date == t), "straddle"] *= 4.0
    R = DR.rule_inputs(e, d, CFG, dates)
    i = 130
    assert R.size[i] == pytest.approx(0.6)
    assert DR.leg_weight(R, "put", "w1", CFG)[i] == pytest.approx(0.6)


def test_tilt_direction_and_fomc():
    e, d, dates = synth()
    e.loc[(e.m == 52), "ret_sofar"] = 0.01
    fomc_day = dates[100]
    R = DR.rule_inputs(e, d, CFG, dates, [fomc_day])
    base = DR.leg_weight(R, "call", "w2", CFG, use=("size",))
    np.testing.assert_allclose(DR.leg_weight(R, "call", "w2", CFG, use=("size", "tilt")), base * 0.8)
    np.testing.assert_allclose(DR.leg_weight(R, "put", "w2", CFG, use=("size", "tilt")), base * 1.2)
    assert DR.leg_weight(R, "put", "w2", CFG)[100] == 0.0
    w1 = DR.leg_weight(R, "put", "w1", CFG)
    assert w1[100] == R.size[100]
    assert np.array_equal(w1, R.size)


def test_missing_target_date_is_neutral():
    e, d, dates = synth()
    extra = pd.Timestamp("2030-01-02")
    R = DR.rule_inputs(e, d, CFG, dates.append(pd.DatetimeIndex([extra])))
    assert R.size[-1] == 1.0 and not R.up["w2"][-1]


def test_short_history_changes_windows():
    e, d, dates = synth()
    full = DR.rule_inputs(e, d, CFG, dates[::2])
    short = DR.rule_inputs(e, d, CFG, dates[::2], history=dates[::2])
    assert not np.array_equal(full.size, short.size)


def test_book_pnl_sums_weighted_legs():
    e, d, dates = synth()
    R = DR.rule_inputs(e, d, CFG, dates)
    a, b = np.arange(len(dates), dtype=float), np.ones(len(dates))
    p = DR.book_pnl({("put", "w1"): a, ("call", "w3"): b}, R, CFG)
    np.testing.assert_allclose(p, DR.leg_weight(R, "put", "w1", CFG) * a + DR.leg_weight(R, "call", "w3", CFG) * b)
