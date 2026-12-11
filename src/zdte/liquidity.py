"""Execution at size against one-minute quotes with displayed sizes (chains from quotes.chain_from_quotes(..., sizes=True): rows bid, ask,
bid size, ask size).

Impact: a marketable order of q contracts fills layer by layer, the displayed size at the touch and then one tick worse per further layer of the
same size (depth beyond the top of book is not recorded). Our own fills deplete the book: contracts taken at a strike refill at rate rho per minute,
and the opposite side (calls vs puts) counts lam of its outstanding depletion against the available size. Entry slices are capped at a share of the
available displayed size; stops buy back through the same depleted book. Our flow does not move the historical mid.

Schedules take entry minutes, windows and delta targets as arguments; none are defaulted."""
import heapq
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .margin import reg_t_naked, span_naked
from .quotes import MINUTES


def _tick_etf(px):
    return 0.01


def _tick_index(px):
    return 0.05 if px < 3 else 0.10


def _tick_nq(px):
    return 0.05 if px < 5 else 0.25


@dataclass(frozen=True)
class Venue:
    """Exchange conventions of one option root: tick ladder, sane-spread floor, fee per contract per side, point value."""
    tick: Callable[[float], float]
    sane_floor: float
    fee: float
    mult: float = 100.0
    futures_option: bool = False

    def requirement(self, spot, strike, call):
        """Naked requirement per contract, premium excluded (SPAN-style 4 % scan for options on futures, else Reg-T 15 %)."""
        if self.futures_option:
            return float(span_naked(spot, strike, call, 0.04, 0.005, self.mult))
        return float(reg_t_naked(spot, strike, call, 0.0, 0.15, self.mult))


VENUES = {
    "QQQ": Venue(_tick_etf, 0.02, 0.65), "SPY": Venue(_tick_etf, 0.02, 0.65),
    "NDXP": Venue(_tick_index, 0.10, 1.30), "SPXW": Venue(_tick_index, 0.10, 1.30),
    "NQ": Venue(_tick_nq, 0.25, 0.85, 20.0, True),
}


def walk_layers(px, size, q, tick, sell):
    """Average fill of q contracts against a fresh book: whole layers of `size`, one tick worse per layer."""
    s = max(size, 1.0) if np.isfinite(size) else 1.0
    full = int(q // s)
    rem = q - full * s
    sg = -1 if sell else 1
    return (s * (full * px + sg * tick * full * (full - 1) / 2) + rem * (px + sg * tick * full)) / q


def _f_int(x, s):
    n = np.floor(x / s)
    return s * n * (n - 1) / 2 + n * (x - n * s)


def walk(px, size, depth, q, tick, sell):
    """Average fill of q contracts starting `depth` contracts into a book of layer size `size` (continuous in depth)."""
    s = max(size, 1.0) if np.isfinite(size) else 1.0
    pen = (_f_int(depth + q, s) - _f_int(depth, s)) / q * tick
    return px - pen if sell else px + pen


@dataclass
class DepletionBook:
    """Outstanding depletion per (side 'b' / 'a', strike, call), decaying at refill rate rho per minute."""
    rho: float
    lam: float
    d: dict = field(default_factory=dict)

    def depth(self, side, strike, call, t, rho=None):
        r = self.rho if rho is None else rho
        own = other = 0.0
        for (sd, k, c), st in self.d.items():
            if sd != side:
                continue
            v = st[0] * (1 - r) ** (t - st[1])
            if k == strike and c == call:
                own += v
            elif c != call:
                other += v
        return own + self.lam * other

    def take(self, side, strike, call, t, q):
        st = self.d.get((side, strike, call))
        cur = 0.0 if st is None else st[0] * (1 - self.rho) ** (t - st[1])
        self.d[(side, strike, call)] = [cur + q, t]


def trailing_spread_median(bid, ask, window=15, min_periods=3):
    """Median quoted spread over the previous `window` minutes (positive spreads only), excluding the current minute."""
    sp = pd.Series(np.asarray(ask) - np.asarray(bid)).where(lambda s: s > 0)
    return sp.rolling(window, min_periods=min_periods).median().shift(1).to_numpy()


def fast_move_mask(spot, move=0.008, lookback=5):
    """Minutes where |spot / spot `lookback` minutes earlier - 1| > move."""
    spot = np.asarray(spot, float)
    out = np.zeros(len(spot), bool)
    for s in range(len(spot)):
        p = max(s - lookback, 0)
        out[s] = np.isfinite(spot[s]) and np.isfinite(spot[p]) and abs(spot[s] / spot[p] - 1) > move
    return out


def _settle(cr, q, strike, call, settle, venue):
    intr = max(settle - strike, 0) if call else max(strike - settle, 0)
    return (cr - intr) * q * venue.mult - venue.fee * q * (2 if intr > 0 else 1)


def simulate_book(chain, medians, legs, Q, policy, k, rho, lam, cap, settle, venue, window=10):
    """One book of naked legs sharing a depletion state. legs: list of (entry minute, strike, call, label, spot at entry). policy 'now' (one
    market order), 'twap' (equal slices over `window` minutes) or 'patient' (sell up to the available size while the spread is at or below its
    trailing median, the rest in the last minute). cap = share of the available size per minute (None = uncapped); what is left at the end of the
    window is abandoned. Stops (k x the average credit, sane quotes) are watched from the minute after each fill and buy back through the ask book.
    Returns ([(P&L per target contract, fill fraction)] per leg, intraday low of the marked book per target contract, peak margin per target
    contract (larger side, premium in))."""
    bk = DepletionBook(rho, lam)
    mult, fee = venue.mult, venue.fee
    n = len(legs)
    filled, cash = np.zeros(n), np.zeros(n)
    first, done, stopped, last_t, exit_t = [None] * n, [False] * n, [None] * n, [None] * n, [None] * n
    fills = [[] for _ in range(n)]
    steps = {}
    for i, (m, strike, call, _, _) in enumerate(legs):
        span = [m] if policy == "now" else list(range(m, min(m + window, MINUTES)))
        for j, t in enumerate(span):
            steps.setdefault(t, []).append((i, j, len(span)))
    heap = []

    def stop_from(i, t0, t1):
        _, strike, call, _, _ = legs[i]
        A = chain[(strike, call)]
        b, a = A[0][t0:t1], A[1][t0:t1]
        mid = 0.5 * (a + b)
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(b) & np.isfinite(a) & (a > 0) & ((a - b) <= np.maximum(venue.sane_floor, 0.5 * mid)) & (mid >= k * cash[i] / filled[i])
        idx = np.flatnonzero(ok)
        return t0 + int(idx[0]) if len(idx) else None

    def buyback(i, t):
        _, strike, call, _, _ = legs[i]
        A = chain[(strike, call)]
        aa = A[1][t]
        x0 = bk.depth("a", strike, call, t)
        stopped[i] = walk(aa, A[3][t], x0, filled[i], venue.tick(aa), False)
        bk.take("a", strike, call, t, filled[i])
        exit_t[i] = t

    for t in sorted(steps):
        while heap and heap[0][0] < t:
            s, i = heapq.heappop(heap)
            buyback(i, s)
        for i, j, N in steps[t]:
            if done[i]:
                continue
            _, strike, call, _, _ = legs[i]
            A = chain[(strike, call)]
            b, a, bs = A[0][t], A[1][t], A[2][t]
            if first[i] is not None:
                s = stop_from(i, last_t[i] + 1, t + 1)
                if s is not None:
                    buyback(i, s)
                    done[i] = True
                    continue
            if np.isfinite(b) and b > 0:
                remain = Q - filled[i]
                x0 = bk.depth("b", strike, call, t)
                avail = max((bs if np.isfinite(bs) else 1.0) - x0, 0.0)
                if policy == "now":
                    q = remain
                elif policy == "twap":
                    q = min(Q * (j + 1) / N - filled[i], remain)
                    q = min(q, cap * avail) if cap is not None else q
                else:
                    med = medians[(strike, call)][t]
                    if j == N - 1:
                        q = remain if cap is None else min(remain, cap * avail)
                    elif np.isfinite(med) and (a - b) <= med:
                        q = min(remain, (cap if cap is not None else 1.0) * avail)
                    else:
                        q = 0.0
                if q > 1e-9:
                    px = max(walk(b, bs, x0, q, venue.tick(b), True), 0.0)
                    bk.take("b", strike, call, t, q)
                    cash[i] += px * q
                    filled[i] += q
                    fills[i].append((t, q, px))
                    first[i] = t if first[i] is None else first[i]
                    last_t[i] = t
            if j == N - 1:
                if last_t[i] is None:
                    done[i] = True
                else:
                    done[i] = True
                    if filled[i] > 0 and stopped[i] is None:
                        s = stop_from(i, last_t[i] + 1, MINUTES)
                        if s is not None:
                            heapq.heappush(heap, (s, i))
    while heap:
        s, i = heapq.heappop(heap)
        buyback(i, s)
    out = []
    mtm, mg_put, mg_call, tt = np.zeros(MINUTES), np.zeros(MINUTES), np.zeros(MINUTES), np.arange(MINUTES)
    for i, (m, strike, call, _, S0) in enumerate(legs):
        if filled[i] <= 0:
            out.append((0.0, 0.0))
            continue
        fq, fc = np.zeros(MINUTES), np.zeros(MINUTES)
        for t, q, px in fills[i]:
            fq[t] += q
            fc[t] += q * px
        fq, fc = np.cumsum(fq), np.cumsum(fc)
        end = exit_t[i] if exit_t[i] is not None else MINUTES
        ask = chain[(strike, call)][1]
        mark = np.where(np.isfinite(ask), ask, np.where(fq > 0, fc / np.maximum(fq, 1e-9), 0.0))
        live = tt < end
        req_t = np.where(live, fq * venue.requirement(S0, strike, call) + fq * mark * mult, 0.0)
        if call:
            mg_call += req_t
        else:
            mg_put += req_t
        if stopped[i] is not None:
            pnl = (cash[i] - stopped[i] * filled[i]) * mult - 2 * fee * filled[i]
            mtm += np.where(live, (fc - fq * mark) * mult - fee * fq, pnl)
        else:
            pnl = _settle(cash[i] / filled[i], filled[i], strike, call, settle, venue)
            mtm += (fc - fq * mark) * mult - fee * fq
            mtm[-1] += pnl - ((fc[-1] - fq[-1] * mark[-1]) * mult - fee * fq[-1])
        out.append((pnl / Q, filled[i] / Q))
    return out, min(mtm.min(), 0.0) / Q, np.maximum(mg_put, mg_call).max() / Q


def _sell(chain, bk, strike, call, t, want, cap, venue):
    """Size of one capped entry slice at minute t: (contracts, bid, bid size, depth), or None without a positive bid."""
    A = chain[(strike, call)]
    b, bs = A[0][t], A[2][t]
    if not (np.isfinite(b) and b > 0):
        return None
    x0 = bk.depth("b", strike, call, t)
    avail = max((bs if np.isfinite(bs) else 1.0) - x0, 0.0)
    q = min(want, cap * avail)
    return q, b, bs, x0


def _shade(bk, strikes, strike, call, t, q, weights):
    arr = strikes[call]
    i0 = int(np.searchsorted(arr, strike))
    for d_, w_ in weights:
        for ii in (i0 - d_, i0 + d_):
            if 0 <= ii < len(arr):
                bk.take("b", float(arr[ii]), call, t, w_ * q)


def stream_entries(chain, picks, strikes, windows, target, Q, bk, cap, venue, offsets=(0.0,), shade=False,
                   fade=(2, 5), neighbours=((1, 0.5), (2, 0.25))):
    """Constant-delta streaming. windows: list of (first minute, end minute exclusive, scheduled entries); per window and side the cumulative target
    Q x entries x (j + 1) / minutes is sold minute by minute at that minute's `target`-delta strike (picks[t] = (spot, {(call, delta): strike})),
    split equally over delta offsets, capped at cap x the available size; shortfalls carry forward. shade: every slice also depletes neighbouring
    strikes and the bid fades one tick from the fade[0]+1-th slice of a stream and two from the fade[1]+1-th.
    Returns legs [(strike, call, minute, contracts, credit)]."""
    ev = sorted((t, g, call, j, len(range(a0, min(a1, MINUTES))))
                for g, (a0, a1, _) in enumerate(windows) for call in (False, True) for j, t in enumerate(range(a0, min(a1, MINUTES))))
    sold, nsl, legs = {}, {}, []
    for t, g, call, j, nmin in ev:
        pk = picks.get(t)
        if pk is None:
            continue
        want = Q * windows[g][2] * (j + 1) / nmin - sold.get((g, call), 0.0)
        if want <= 1e-9:
            continue
        got = 0.0
        for o in offsets:
            key = (call, round(target + o, 2))
            if key not in pk[1]:
                continue
            strike = pk[1][key]
            r = _sell(chain, bk, strike, call, t, want / len(offsets), cap, venue)
            if r is None:
                continue
            q, b, bs, x0 = r
            if q <= 1e-9:
                continue
            tk = venue.tick(b)
            n = nsl.get((g, call), 0)
            bb = b - tk * ((n >= fade[0]) + (n >= fade[1])) if shade else b
            if bb <= 0:
                continue
            px = max(walk(bb, bs, x0, q, tk, True), 0.0)
            bk.take("b", strike, call, t, q)
            got += q
            if shade:
                _shade(bk, strikes, strike, call, t, q, neighbours)
            legs.append((strike, call, t, q, px))
        if got > 0:
            sold[(g, call)] = sold.get((g, call), 0.0) + got
            nsl[(g, call)] = nsl.get((g, call), 0) + 1
    return legs


def jitter_entries(chain, picks, strikes, windows, target, Q, bk, cap, venue, rng, rng_offset=None, offsets=(-0.02, 0.0, 0.02), shade=False,
                   max_child=5, requeue=(1.0, 3.0), fade=(2, 5), neighbours=((1, 0.5), (2, 0.25))):
    """Randomised streaming: per window and side, Q x entries cut into child orders of 1..max_child contracts at uniform random times inside the
    window, each sold at that minute's target-delta strike (with rng_offset: a random strike among target + offsets). A capped remainder is
    re-queued 1-3 minutes later inside the window, else left unfilled. Random draws are taken window by window in list order, so
    the same seed and window list give the same schedule. Returns legs [(strike, call, minute, contracts, credit)]."""
    pick_off = (lambda: offsets[int(rng_offset.integers(0, len(offsets)))]) if rng_offset is not None else (lambda: 0.0)
    ev = []
    for g, (a0, a1, n_ent) in enumerate(windows):
        a1 = min(a1, MINUTES)
        tgt = Q * n_ent
        for call in (False, True):
            sizes = []
            while sum(sizes) < tgt - 1e-9:
                sizes.append(min(int(rng.integers(1, max_child + 1)), tgt - sum(sizes)))
            times = np.sort(rng.uniform(a0, a1, len(sizes)))
            ev += [(tm, g, call, q, pick_off()) for tm, q in zip(times, sizes)]
    heapq.heapify(ev)
    end = {g: min(w[1], MINUTES) for g, w in enumerate(windows)}
    legs, nsl = [], {}
    while ev:
        tm, g, call, want, off = heapq.heappop(ev)
        t = int(tm)
        pk = picks.get(t)
        key = (call, round(target + off, 2))
        if pk is None or key not in pk[1]:
            continue
        strike = pk[1][key]
        r = _sell(chain, bk, strike, call, t, want, cap, venue)
        if r is None:
            continue
        q, b, bs, x0 = r
        t2 = tm + rng.uniform(*requeue)
        rest = want - max(q, 0.0)
        if rest > 1e-9 and t2 < end[g]:
            heapq.heappush(ev, (t2, g, call, rest, pick_off()))
        if q <= 1e-9:
            continue
        tk = venue.tick(b)
        n = nsl.get((g, call), 0)
        bb = b - tk * ((n >= fade[0]) + (n >= fade[1])) if shade else b
        if bb <= 0:
            continue
        px = max(walk(bb, bs, x0, q, tk, True), 0.0)
        bk.take("b", strike, call, t, q)
        nsl[(g, call)] = n + 1
        if shade:
            _shade(bk, strikes, strike, call, t, q, neighbours)
        legs.append((strike, call, t, q, px))
    return legs


def stop_triggers(chain, legs, ks, venue):
    """First minute after each leg's entry with a sane quote and mid >= k x credit (None when it never fires). ks: one multiple per leg."""
    out = []
    for (strike, call, t, q, cr), k in zip(legs, ks):
        A = chain[(strike, call)]
        b, a = A[0][t + 1:], A[1][t + 1:]
        mid = 0.5 * (a + b)
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(b) & np.isfinite(a) & (a > 0) & ((a - b) <= np.maximum(venue.sane_floor, 0.5 * mid)) & (mid >= k * cr)
        idx = np.flatnonzero(ok)
        out.append(t + 1 + int(idx[0]) if len(idx) else None)
    return out


def delay_fills(triggers, legs, mode, crisis=None, sane=None, lag=5):
    """Fill minute of each triggered stop. mode 'mid': the trigger minute; 'fw': not while the underlying moves fast (crisis) or the quote is not
    sane, dropped if that runs past the close; 'lag': `lag` minutes late, then the first sane minute; 'hold': no stops. sane: {(strike, call):
    bool[390]}."""
    if mode == "hold":
        return [None] * len(legs)
    out = []
    for (strike, call, t, q, cr), s in zip(legs, triggers):
        if s is None:
            out.append(None)
            continue
        sn = sane[(strike, call)] if sane is not None else None
        if mode == "fw":
            while s < MINUTES and (crisis[s] or not sn[s]):
                s += 1
            s = s if s < MINUTES else None
        elif mode == "lag":
            u = min(s + lag, MINUTES - 1)
            while u < MINUTES - 1 and not sn[u]:
                u += 1
            s = u
        out.append(s)
    return out


def buy_back(chain, legs, fill_minutes, bk, venue, crisis=None, crisis_size=0.25, crisis_refill=0.5):
    """Stop buy-backs in time order through the ask book. In a crisis minute the displayed size is cut to crisis_size and the refill rate is
    scaled by crisis_refill. Returns the average buy-back price per leg (None when not stopped)."""
    heap = [(s, i) for i, s in enumerate(fill_minutes) if s is not None]
    heapq.heapify(heap)
    px = [None] * len(legs)
    while heap:
        s, i = heapq.heappop(heap)
        strike, call, t, q, cr = legs[i]
        A = chain[(strike, call)]
        aa, size = A[1][s], A[3][s]
        if crisis is not None and crisis[s]:
            x0 = bk.depth("a", strike, call, s, bk.rho * crisis_refill)
            size = (size if np.isfinite(size) else 1.0) * crisis_size
        else:
            x0 = bk.depth("a", strike, call, s)
        px[i] = walk(aa, size, x0, q, venue.tick(aa), False)
        bk.take("a", strike, call, s, q)
    return px


def book_pnl(legs, stop_px, settle, venue):
    """Total $ of a book of filled legs: stopped legs at their buy-back price, the rest at intrinsic."""
    tot = 0.0
    for (strike, call, t, q, cr), p in zip(legs, stop_px):
        tot += (cr - p) * q * venue.mult - 2 * venue.fee * q if p is not None else _settle(cr, q, strike, call, settle, venue)
    return tot


def simulate_stream(chain, picks, spot, strikes, windows, target, Q, k, settle, venue, rho, lam, cap, stress=(), ladder=None, offsets=(0.0,),
                    move=0.008, lookback=5):
    """Streaming book with optional stress layers and mitigations. stress: 'xf' crisis exits in fast-move minutes, 'xa' crisis exits on every
    stop, 'sh' surface shading and bid fade. ladder: half-width w splits each slice into 5 tranches with stops at k x linspace(1 - w, 1 + w).
    offsets: strike split over target delta + offsets. Returns (P&L per target contract, fill fraction)."""
    bk = DepletionBook(rho, lam)
    legs = stream_entries(chain, picks, strikes, windows, target, Q, bk, cap, venue, offsets, shade="sh" in stress)
    ks_t = list(k * np.linspace(1 - ladder, 1 + ladder, 5)) if ladder else [k]
    tr = [(s, c, t, q / len(ks_t), cr) for (s, c, t, q, cr) in legs for _ in ks_t]
    ks = [kt for _ in legs for kt in ks_t]
    crisis = np.ones(MINUTES, bool) if "xa" in stress else (fast_move_mask(spot, move, lookback) if "xf" in stress else None)
    px = buy_back(chain, tr, stop_triggers(chain, tr, ks, venue), bk, venue, crisis)
    total_target = Q * sum(w[2] for w in windows) * 2
    return book_pnl(tr, px, settle, venue) / Q, sum(x[3] for x in tr) / total_target


def simulate_jitter(chain, picks, spot, strikes, windows, target, Q, k, settle, venue, rho, lam, cap, rng, rng_offset=None, stress=(),
                    offsets=(-0.02, 0.0, 0.02), move=0.008, lookback=5):
    """Jittered child orders (jitter_entries) with stops at k x each child's credit through the shared book. Returns (P&L per target contract,
    fill fraction)."""
    bk = DepletionBook(rho, lam)
    legs = jitter_entries(chain, picks, strikes, windows, target, Q, bk, cap, venue, rng, rng_offset, offsets, shade="sh" in stress)
    crisis = fast_move_mask(spot, move, lookback) if "xf" in stress else None
    px = buy_back(chain, legs, stop_triggers(chain, legs, [k] * len(legs), venue), bk, venue, crisis)
    return book_pnl(legs, px, settle, venue) / Q, sum(x[3] for x in legs) / (Q * sum(w[2] for w in windows) * 2)
