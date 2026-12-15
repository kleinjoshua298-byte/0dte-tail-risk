import numpy as np
import pandas as pd
import pytest

from zdte import metrics as M
from zdte import score as S


def test_ziemba_equals_sortino_without_negative_skew():
    r = np.array([0.01, -0.01, 0.02, -0.005, 0.015, 0.0, -0.002, 0.03])   # positive skew -> no penalty
    dsd = np.sqrt((np.minimum(r, 0) ** 2).mean())
    assert pd.Series(r).skew() > 0
    assert S.ziemba(r) == pytest.approx(r.mean() * np.sqrt(252) / dsd)


def test_ziemba_penalises_negative_skew():
    r = np.array([0.01, 0.01, 0.01, 0.01, -0.03, 0.01, 0.01])
    sk = pd.Series(r).skew()
    dsd = np.sqrt((np.minimum(r, 0) ** 2).mean())
    assert sk < 0
    assert S.ziemba(r) == pytest.approx(r.mean() * np.sqrt(252) / dsd / (1 - sk))


def test_kazemi_at_zero_hurdle_is_omega():
    r = np.random.default_rng(1).normal(0.001, 0.01, 300)
    assert S.kazemi(r, 0.0) == pytest.approx(M.table_metrics(r)["omega"])
    assert S.kazemi(r, 0.002) < S.kazemi(r, 0.0)


def test_shadow_drawdown_hand_case():
    r = np.array([0.02, -0.01, 0.01])
    w = np.array([-0.01, -0.03, 0.0])
    # day 1: low = 0 - 0.01 vs peak 0 -> -0.01; day 2: low = 0.02 - 0.03 vs peak 0.02 -> -0.03; day 3: 0.01 + 0 vs 0.02
    assert np.allclose(S.shadow_drawdown(r, w), [-0.01, -0.03, -0.01])
    assert S.shadow_ulcer(r, w) == pytest.approx(np.sqrt((0.01 ** 2 + 0.03 ** 2 + 0.01 ** 2) / 3))


def test_shadow_ulcer_at_least_closing_ulcer():
    rng = np.random.default_rng(2)
    r = rng.normal(0.0005, 0.01, 500)
    w = np.minimum(r, 0) - np.abs(rng.normal(0, 0.005, 500))
    assert S.shadow_ulcer(r, w) >= np.sqrt((M.drawdown(r) ** 2).mean())


def test_regime_dd():
    r = np.array([0.01, -0.02, 0.005, 0.03, -0.01, 0.0])
    under = M.drawdown(r) < 0
    high = np.array([True, True, False, False, True, False])
    assert S.regime_dd(r, high) == pytest.approx(under[high].mean() / under[~high].mean())
    assert np.isnan(S.regime_dd(r, np.ones(6, bool)))


def test_skew_slope_recovers_line_and_ignores_far_strikes():
    k = np.linspace(-0.05, 0.05, 41)
    iv = 0.2 - 1.5 * k
    iv[np.abs(k) > 0.02] = 9.9            # outside the band: ignored
    assert S.skew_slope(k, iv) == pytest.approx(-1.5)
    assert S.trper(np.full(10, 0.001), -1.5) == pytest.approx(0.252 / 1.5)


def test_consistency_shape():
    q, m = S.consistency([100, 100, 100, 100, -5], [110, 102.5, 95, 80, 50])
    assert np.allclose(q, [1.1, 1.025, 0.95, 0.8, 0.0])
    assert m[0] == pytest.approx(1.2) and m[1] == pytest.approx(1.2)
    assert m[2] == pytest.approx(1.0)
    assert 0 < m[3] < 1 and m[4] < m[3]


def _population(n=60, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        r = rng.normal(0.0002 * i, 0.01, 400)
        w = np.minimum(r, 0) - np.abs(rng.normal(0, 0.004, 400))
        mk = rng.normal(0, 0.01, 400)
        row = M.table_metrics(r, mk)
        row.update(S.specialised_metrics(r, w, 0.0001, rng.random(400) > 0.5, 0.8))
        row.update(usd_day=r.mean() * 1e5, capital=1e5)
        rows.append(row)
    return pd.DataFrame(rows)


def test_score_range_and_monotone_in_return():
    D = S.score(_population())
    assert D.score.between(1, 100).all()
    assert {"return_pct", "efficiency_pct", "safety_pct"} <= set(D.columns)
    # mean return rises with i; the top third should outscore the bottom third on average
    assert D.score.iloc[-20:].mean() > D.score.iloc[:20].mean()


def test_score_needs_every_field():
    D = _population(10).drop(columns=["kazemi"])
    with pytest.raises(KeyError):
        S.score(D)


def test_consistency_factor_only_lowers_or_keeps_at_full_credit():
    D = _population()
    a = S.score(D)
    b = S.score(D.assign(usd_train=1.0, usd_holdout=1.1))     # full credit: multiplier 1.2 / 1.2
    c = S.score(D.assign(usd_train=1.0, usd_holdout=0.5))
    assert (a.score == b.score).all()
    assert (c.score <= a.score).all() and (c.score < a.score).any()
