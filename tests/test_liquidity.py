import numpy as np
import pytest

from conftest import NMIN
from zdte import legs as L
from zdte import liquidity as LQ

NDX = LQ.VENUES["NDXP"]


@pytest.mark.parametrize("q", [1.0, 7.0, 10.0, 25.0, 33.5])
def test_walk_matches_layers_from_top(q):
    for sell in (True, False):
        assert LQ.walk(5.0, 10.0, 0.0, q, 0.1, sell) == pytest.approx(LQ.walk_layers(5.0, 10.0, q, 0.1, sell))


def test_walk_depth_and_direction():
    assert LQ.walk(5.0, 10.0, 0.0, 10.0, 0.1, True) == pytest.approx(5.0)
    assert LQ.walk(5.0, 10.0, 0.0, 20.0, 0.1, True) == pytest.approx(4.95)
    assert LQ.walk(5.0, 10.0, 10.0, 10.0, 0.1, True) == pytest.approx(4.9)
    assert LQ.walk(5.0, 10.0, 10.0, 10.0, 0.1, False) == pytest.approx(5.1)
    assert LQ.walk(5.0, np.nan, 0.0, 2.0, 0.1, True) == pytest.approx(4.95)


def test_ticks():
    assert LQ.VENUES["QQQ"].tick(9.0) == 0.01
    assert NDX.tick(2.9) == 0.05 and NDX.tick(3.0) == 0.10
    assert LQ.VENUES["NQ"].tick(4.9) == 0.05 and LQ.VENUES["NQ"].tick(5.0) == 0.25


def test_depletion_book_refills():
    bk = LQ.DepletionBook(rho=0.5, lam=0.5)
    bk.take("b", 100.0, True, 0, 10.0)
    assert bk.depth("b", 100.0, True, 2) == pytest.approx(2.5)
    assert bk.depth("b", 90.0, False, 1) == pytest.approx(0.5 * 5.0)
    assert bk.depth("b", 110.0, True, 1) == 0.0
    assert bk.depth("a", 100.0, True, 1) == 0.0
    assert bk.depth("b", 100.0, True, 1, rho=0.0) == pytest.approx(10.0)
    bk.take("b", 100.0, True, 1, 1.0)
    assert bk.depth("b", 100.0, True, 1) == pytest.approx(6.0)


def test_fast_move_mask():
    s = np.full(20, 100.0)
    s[10:] = 101.0
    m = LQ.fast_move_mask(s, 0.008, 5)
    assert m[10:15].all() and not m[:10].any() and not m[15:].any()


def chain_one(b0=2.0, a0=2.2, size=1e6):
    b, a = np.full(NMIN, b0), np.full(NMIN, a0)
    return {(20500.0, True): np.vstack([b, a, np.full(NMIN, size), np.full(NMIN, size)])}


def test_book_at_one_lot_matches_naked_leg():
    for stop_at in (None, 50):
        P = chain_one()
        if stop_at:
            P[(20500.0, True)][0, stop_at:], P[(20500.0, True)][1, stop_at:] = 3.9, 4.1
        settle = 20000.0
        res, low, peak = LQ.simulate_book(P, None, [(13, 20500.0, True, "w", 20000.0)], 1, "now", 2.0, 1.0, 0.0, None, settle, NDX)
        want = L.naked_leg(P[(20500.0, True)][0], P[(20500.0, True)][1], 13, settle, 20500.0, True, (2.0,), NDX.fee)[2.0]
        assert res[0][0] == pytest.approx(want) and res[0][1] == 1.0
        assert low <= 0 and peak == pytest.approx(NDX.requirement(20000.0, 20500.0, True) + 2.2 * 100)


def test_book_size_costs_and_cap():
    P = chain_one(size=10.0)
    one = LQ.simulate_book(P, None, [(13, 20500.0, True, "w", 20000.0)], 1, "now", 2.0, 1.0, 0.0, None, 20000.0, NDX)[0][0][0]
    big = LQ.simulate_book(P, None, [(13, 20500.0, True, "w", 20000.0)], 50, "now", 2.0, 1.0, 0.0, None, 20000.0, NDX)[0][0][0]
    assert big < one
    capped = LQ.simulate_book(P, None, [(13, 20500.0, True, "w", 20000.0)], 500, "twap", 2.0, 0.0, 0.0, 0.5, 20000.0, NDX, window=10)
    assert capped[0][0][1] < 1.0


def stream_setup(size=1e6):
    P = chain_one(size=size)
    picks = {t: (20000.0, {(True, 0.07): 20500.0}) for t in range(NMIN)}
    strikes = {True: np.array([20450.0, 20500.0, 20550.0]), False: np.array([])}
    return P, picks, strikes


def test_stream_fills_and_settles():
    P, picks, strikes = stream_setup()
    pnl, fill = LQ.simulate_stream(P, picks, np.full(NMIN, 20000.0), strikes, [(33, 51, 3)], 0.07, 5, 2.0, 20000.0, NDX, 0.5, 0.5, 0.5)
    assert fill == pytest.approx(0.5)
    assert pnl == pytest.approx(3 * (2.0 * 100 - NDX.fee))


def test_stream_stress_costs_more():
    P, picks, strikes = stream_setup(size=5.0)
    P[(20500.0, True)][0, 100:], P[(20500.0, True)][1, 100:] = 4.9, 5.1
    args = (P, picks, np.full(NMIN, 20000.0), strikes, [(33, 51, 3)], 0.07, 25, 2.0, 21000.0, NDX, 0.5, 0.5, 0.5)
    base = LQ.simulate_stream(*args)[0]
    assert LQ.simulate_stream(*args, stress=("xa",))[0] < base
    assert LQ.simulate_stream(*args, stress=("sh",))[0] < base
    assert LQ.simulate_stream(*args, ladder=1e-12)[0] == pytest.approx(base)


def test_jitter_reproducible_and_bounded():
    P, picks, strikes = stream_setup()
    run = lambda seed: LQ.jitter_entries(P, picks, strikes, [(33, 51, 3)], 0.07, 10, LQ.DepletionBook(0.5, 0.5), 0.5, NDX,
                                         np.random.default_rng(seed))
    a, b = run(1), run(1)
    assert a == b
    assert all(1 <= x[3] <= 5 and 33 <= x[2] < 51 for x in a)
    assert sum(x[3] for x in a) == pytest.approx(10 * 3)
    pnl, fill = LQ.simulate_jitter(P, picks, np.full(NMIN, 20000.0), strikes, [(33, 51, 3)], 0.07, 10, 2.0, 20000.0, NDX, 0.5, 0.5, 0.5,
                                   np.random.default_rng(1))
    assert fill == pytest.approx(0.5) and pnl == pytest.approx(3 * (200 - NDX.fee))


def test_delay_fills():
    legs = [(1.0, True, 0, 1.0, 1.0)]
    crisis = np.zeros(NMIN, bool)
    crisis[50:53] = True
    sane = {(1.0, True): np.ones(NMIN, bool)}
    sane[(1.0, True)][55:58] = False
    assert LQ.delay_fills([50], legs, "mid") == [50]
    assert LQ.delay_fills([50], legs, "fw", crisis, sane) == [53]
    assert LQ.delay_fills([50], legs, "lag", crisis, sane) == [58]
    assert LQ.delay_fills([50], legs, "hold") == [None]
    assert LQ.delay_fills([None], legs, "fw", crisis, sane) == [None]
