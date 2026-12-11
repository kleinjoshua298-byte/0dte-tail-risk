import numpy as np
import pytest

from zdte import margin as M


def test_reg_t_naked():
    assert M.reg_t_naked(500.0, 480.0, False, 1.0) == pytest.approx((0.15 * 500 - 20 + 1.0) * 100)
    assert M.reg_t_naked(500.0, 600.0, True, 0.1) == pytest.approx((0.10 * 600 + 0.1) * 100)
    assert M.reg_t_naked(500.0, 480.0, False, 1.0, p=0.20) > M.reg_t_naked(500.0, 480.0, False, 1.0)


def test_span_naked():
    assert M.span_naked(20000.0, 19800.0, False, mult=20.0) == pytest.approx((800 - 200) * 20)
    assert M.span_naked(20000.0, 21000.0, True, mult=20.0) == pytest.approx(100 * 20)


def test_spread_and_capital():
    assert M.spread_requirement(5, 1.0, 0.3) == pytest.approx(430.0)
    assert M.spread_requirement(-5, 6.0, 0.3) == 0.0
    pk = M.peak_two_sided([[1, 5, 2], [0, 0, 0]], [[3, 1, 1], [0, 0, 0]])
    assert pk.tolist() == [5, 0]
    assert M.sized_capital(np.r_[np.zeros(50), np.arange(1, 101)]) == pytest.approx(np.percentile(np.arange(1, 101), 95))
