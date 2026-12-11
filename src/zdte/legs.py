"""Single legs of a 0DTE short book: strike selection, stops, exit P&L and wings.

Conventions: a short is sold at the bid of its entry minute (the credit). A stop at multiple k fires at the first quote after entry whose mid is at
least k x credit on a sane quote, and is bought back at that quote's ask. Unstopped shorts settle at intrinsic value against the settlement price.
P&L is in dollars per contract: (credit - exit) x mult - fees, fees per contract per side, two sides when the position is bought back or settles
in the money, one side when it expires worthless. Strategy parameters (target deltas, entry minutes, stop multiples, wing sizes) are arguments
with no defaults."""
import numpy as np

from .pricing import iv_and_delta, year_fraction
from .quotes import MINUTES, is_sane, is_tradeable


def intrinsic(settle, strike, call):
    return max(settle - strike, 0.0) if call else max(strike - settle, 0.0)


def pick_strikes(chain, minute, spot, targets, spread_floor=1.0, spread_frac=0.25):
    """{(is_call, target): strike}: per side, the out-of-the-money strike whose Black-Scholes |delta| (IV from the mid) is nearest each target,
    among quotes with bid > 0, ask >= bid and spread <= max(spread_floor, spread_frac x mid)."""
    ks = [(k, c) for (k, c) in chain if (k > spot if c else k < spot)]
    if not ks:
        return {}
    b = np.array([chain[x][0][minute] for x in ks])
    a = np.array([chain[x][1][minute] for x in ks])
    ok = is_tradeable(b, a, spread_floor, spread_frac)
    if not ok.any():
        return {}
    K = np.array([x[0] for x in ks])[ok]
    C = np.array([x[1] for x in ks])[ok]
    _, dl = iv_and_delta(0.5 * (a + b)[ok], spot, K, year_fraction(minute), C)
    out = {}
    for call in (True, False):
        sel = C == call
        if sel.any():
            for t in targets:
                out[(call, t)] = float(K[sel][np.argmin(np.abs(np.abs(dl[sel]) - t))])
    return out


def quote_stop(bid, ask, entry, credit, k, floor=0.10, frac=0.5):
    """First minute after `entry` with a sane quote (is_sane) and mid >= k x credit -> (minute, ask); (-1, nan) when it never fires."""
    b, a = np.asarray(bid)[entry + 1:], np.asarray(ask)[entry + 1:]
    with np.errstate(invalid="ignore"):
        hit = np.flatnonzero(is_sane(b, a, floor, frac) & (0.5 * (a + b) >= k * credit))
    if not len(hit):
        return -1, np.nan
    return entry + 1 + int(hit[0]), float(a[hit[0]])


def settle_pnl(credit, intr, fee, mult=100.0, fee_if_itm=True):
    """Held to expiry: (credit - intrinsic) x mult; a second fee side when it settles in the money and fee_if_itm."""
    return (credit - intr) * mult - fee * (2 if (intr > 0 and fee_if_itm) else 1)


def naked_leg(bid, ask, entry, settle, strike, call, ks, fee, mult=100.0, floor=0.10):
    """{k: $} for one naked short sold at bid[entry], with a quote stop at every multiple in ks, else settled at intrinsic."""
    cr = float(bid[entry])
    intr = intrinsic(settle, strike, call)
    out = {}
    for k in ks:
        t, px = quote_stop(bid, ask, entry, cr, k, floor)
        out[k] = (cr - px) * mult - 2 * fee if t >= 0 else settle_pnl(cr, intr, fee, mult)
    return out


def tape_stops(tape, legs, ks):
    """Stops from trade prints. tape = quotes.clean_tape(...); legs = DataFrame with m (entry minute), strike, call, bid (credit).
    {(m, strike, call, k): (second, ask)} for the first print at or after the entry minute whose mid >= k x credit; (-1.0, nan) otherwise."""
    g = {key: (v.sec.to_numpy(), v.mid.to_numpy(), v.ask.to_numpy()) for key, v in tape.groupby(["strike", "call"])}
    out = {}
    for r in legs.itertuples():
        x = g.get((r.strike, r.call))
        for k in ks:
            res = (-1.0, np.nan)
            if x is not None:
                sec, md, ak = x
                sel = np.flatnonzero((sec >= r.m * 60) & (md >= k * r.bid))
                if len(sel):
                    res = (sec[sel[0]], ak[sel[0]])
            out[(r.m, r.strike, r.call, k)] = res
    return out


def earliest_stop(tape_stop, minute_stop):
    """Combine a tape stop (second, px) with a one-minute quote stop (minute, px): whichever fires first, in seconds."""
    sec, px = tape_stop
    m, mpx = minute_stop
    if m >= 0 and (sec < 0 or m * 60.0 < sec):
        return m * 60.0, mpx
    return sec, px


def stop_minute(stop_sec):
    """Minute the position is flat after a stop at stop_sec (rounded up, capped at the last minute)."""
    return min(int(np.ceil(stop_sec / 60)), MINUTES - 1)


def naked_exit_pnl(credit, stop_sec, stop_px, intr, fee, physical, distance=np.inf, close_ask=np.nan, near=1.0, mult=100.0):
    """Exit P&L of a naked short. Stopped: bought at stop_px. Physically settled roots: a short ending in the money or within `near` of it
    (distance = strike - settle for calls, settle - strike for puts) is bought back at the last-minute ask (intrinsic + 0.05 when unquoted),
    never below intrinsic. Otherwise settles at intrinsic, with an exercise fee only on physical roots."""
    if stop_sec >= 0:
        return (credit - stop_px) * mult - 2 * fee
    if physical and distance < near:
        a = close_ask if np.isfinite(close_ask) else intr + 0.05
        return (credit - max(a, intr)) * mult - 2 * fee
    return settle_pnl(credit, intr, fee, mult, fee_if_itm=physical)


def spread_leg(credit, wing_ask, strike, wing_strike, call, settle, stop_sec, stop_px, wing_bid, fee, mult=100.0):
    """Short + long wing. Stopped: short bought at stop_px, wing sold at its bid in the stop minute (0 when unquoted). Unstopped: both settle at
    intrinsic. wing_bid = the wing's bid per session minute."""
    if stop_sec >= 0:
        wb = wing_bid[stop_minute(stop_sec)]
        return (credit - stop_px) * mult - 2 * fee + ((wb if np.isfinite(wb) else 0.0) - wing_ask) * mult - 2 * fee
    wint = intrinsic(settle, wing_strike, call)
    return settle_pnl(credit, intrinsic(settle, strike, call), fee, mult) + (wint - wing_ask) * mult - fee * (2 if wint > 0 else 1)


def _beyond(strikes, strike, call):
    s = np.asarray(strikes, float)
    return s[s > strike] if call else s[s < strike]


def wing_by_points(strike, call, width):
    return strike + width if call else strike - width


def wing_by_percent(strikes, strike, call, pct, spot):
    """Listed strike nearest short +- pct% of spot, further out of the money than the short."""
    ks = _beyond(strikes, strike, call)
    tg = strike + pct / 100.0 * spot if call else strike - pct / 100.0 * spot
    return ks[np.argmin(np.abs(ks - tg))] if len(ks) else np.nan


def wing_by_price(strikes, asks, strike, call, cap):
    """Nearest strike beyond the short whose ask is <= cap. strikes / asks are parallel arrays for one side at the entry minute."""
    s, a = np.asarray(strikes, float), np.asarray(asks, float)
    o = np.argsort(s) if call else np.argsort(-s)
    s, a = s[o], a[o]
    keep = s > strike if call else s < strike
    s, a = s[keep], a[keep]
    ok = np.flatnonzero(np.isfinite(a) & (a > 0) & (a <= cap))
    return s[ok[0]] if len(ok) else np.nan


def wing_by_delta(strikes, abs_deltas, strike, call, target):
    """Strike beyond the short whose |delta| is nearest target."""
    s, d = np.asarray(strikes, float), np.asarray(abs_deltas, float)
    far = s > strike if call else s < strike
    if not far.any():
        return np.nan
    return s[far][np.argmin(np.abs(d[far] - target))]


def mark_curve(samples, entry, end, credit, ask, final, fee, mult=100.0, wing_bid=None, wing_ask=None):
    """Marked-to-market P&L at sample minutes: while open, short at the ask (credit when unquoted) and wing at the bid (0 when unquoted), fees
    for every side in; from `end` on, the realised P&L `final`."""
    samples = np.asarray(samples)
    open_s = (samples >= entry) & (samples < end)
    ms = samples[open_s]
    out = np.zeros(len(samples))
    if wing_bid is None:
        out[open_s] = (credit - np.nan_to_num(ask[ms], nan=credit)) * mult - 2 * fee
    else:
        out[open_s] = (credit - np.nan_to_num(ask[ms], nan=credit)) * mult + (np.nan_to_num(wing_bid[ms], nan=0.0) - wing_ask) * mult - 4 * fee
    out[samples >= end] = final
    return out
