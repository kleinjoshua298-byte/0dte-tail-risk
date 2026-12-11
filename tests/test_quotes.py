import numpy as np
import pandas as pd
import pytest

from conftest import NMIN
from zdte import quotes as Q

DAY = "2025-03-14"


def et(hh, mm, ss=0):
    return pd.Timestamp(f"{DAY} {hh:02d}:{mm:02d}:{ss:02d}", tz="America/New_York")


def test_session_minute_and_second():
    ts = pd.Series([et(9, 30), et(10, 0, 30), et(15, 59)]).dt.tz_convert("UTC")
    assert list(Q.session_minute(ts)) == [0, 30, 389]
    assert Q.session_second(ts) == pytest.approx([0, 1830, 389 * 60])


def test_chain_from_quotes_forward_fills():
    q = pd.DataFrame({"m": [0, 3, 5, -1], "strike": 500.0, "call": True, "bid": [1.0, 1.2, 1.4, 9.0], "ask": [1.1, 1.3, 1.5, 9.0],
                      "bsz": [10, 20, 30, 1], "asz": [11, 21, 31, 1]})
    P = Q.chain_from_quotes(q, sizes=True)
    A = P[(500.0, True)]
    assert A.shape == (4, NMIN)
    assert A[0, 2] == 1.0 and A[0, 4] == 1.2 and A[0, 389] == 1.4
    assert A[3, 4] == 21


def test_fresh_and_stale():
    q = pd.DataFrame({"m": [0, 1, 4], "strike": 500.0, "call": False, "bid": [1.0, np.nan, 1.0], "ask": [1.1, 1.1, 1.1]})
    f = Q.fresh_masks(q)[(500.0, False)]
    assert f[:5].tolist() == [True, False, False, False, True]
    s = Q.stale_mask(f)
    assert s[:6].tolist() == [False, False, True, True, False, False]


def test_chain_matrices_blanks_bad_quotes():
    q = pd.DataFrame({"strike": [500.0, 500.0, 500.0, 495.0], "right": ["CALL", "CALL", "CALL", "PUT"], "m": [0, 2, 5, 1],
                      "bid": [1.00, 1.10, 1.20, 0.50], "ask": [1.05, 1.15, 0.90, 0.55]})
    keys, B, A = Q.chain_matrices(q)
    assert B.shape == A.shape == (2, NMIN)
    ci = keys.index[(keys.right == "CALL") & (keys.strike == 500.0)][0]
    assert B[ci, 1] == 1.00 and B[ci, 2] == 1.10 and B[ci, 5] == 1.10
    pi = keys.index[keys.right == "PUT"][0]
    assert np.isnan(B[pi, 0]) and B[pi, 1] == 0.50


def test_sane_and_tradeable():
    b = np.array([1.0, 0.05, 1.0, np.nan, 0.0])
    a = np.array([1.2, 20.0, 1.05, 1.0, 0.05])
    assert Q.is_sane(b, a, 0.10).tolist() == [True, False, True, False, True]
    assert Q.is_tradeable(b, a, 1.0, 0.25).tolist() == [True, False, True, False, False]


def test_clean_tape():
    t = pd.DataFrame({"ts": [et(9, 29), et(10, 0), et(10, 1), et(10, 2), et(10, 3)], "strike": 510.0, "right": "CALL",
                      "bid": [1.0, 1.0, 1.0, 3.0, 1.0], "ask": [1.1, 1.1, 4.0, 2.9, 1.1], "quote_state": ["valid"] * 4 + ["stale"]})
    c = Q.clean_tape(t)
    assert len(c) == 1 and c.sec.iloc[0] == 1800 and c.call.iloc[0] and c.mid.iloc[0] == pytest.approx(1.05)
