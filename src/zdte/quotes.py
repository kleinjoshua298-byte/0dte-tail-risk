"""One-minute option quotes -> in-memory chains, quote-quality masks and the cleaned trade tape.

Input quote tables need columns m (session minute, 0 = 09:30 ET), strike, call (bool), bid, ask and, for the liquidity model, bsz / asz
(displayed bid / ask size). Timestamps convert with session_minute (New York time). A tape table needs ts (tz-aware), strike, call (or right),
bid, ask and quote_state (the prevailing quote at each trade print; 'valid' when the vendor flags it usable)."""
import numpy as np
import pandas as pd

MINUTES = 390


def session_minute(ts):
    """Minutes after 09:30 New York time for a tz-aware timestamp Series."""
    et = ts.dt.tz_convert("America/New_York") if ts.dt.tz is not None else ts
    return ((et.dt.hour - 9) * 60 + et.dt.minute - 30).to_numpy()


def session_second(ts):
    """Seconds after 09:30 New York time, with sub-second precision."""
    et = ts.dt.tz_convert("America/New_York")
    return (et.dt.hour * 3600 + et.dt.minute * 60 + et.dt.second + et.dt.microsecond / 1e6).to_numpy() - 34200


def chain_from_quotes(q, sizes=False):
    """{(strike, is_call): array} with rows bid, ask (and bid size, ask size when sizes=True) per session minute. Minutes without a quote carry
    the previous quote forward; minutes before the first quote stay NaN. Quotes are used as recorded (no crossed-quote filter)."""
    cols = ("bid", "ask", "bsz", "asz") if sizes else ("bid", "ask")
    out = {}
    for (k, c), g in q.groupby(["strike", "call"]):
        g = g[(g.m >= 0) & (g.m < MINUTES)]
        arr = np.full((len(cols), MINUTES), np.nan)
        for j, col in enumerate(cols):
            arr[j, g.m.to_numpy()] = g[col].to_numpy(float)
        out[(float(k), bool(c))] = pd.DataFrame(arr.T).ffill().to_numpy().T
    return out


def fresh_masks(q):
    """{(strike, is_call): bool[390]} True where the raw bid and ask were both present (ask > 0) that minute, before any forward fill."""
    q = q[(q.m >= 0) & (q.m < MINUTES)]
    out = {}
    for (k, c), g in q.groupby(["strike", "call"]):
        b, a = g.bid.to_numpy(float), g.ask.to_numpy(float)
        f = np.zeros(MINUTES, bool)
        f[g.m.to_numpy()[np.isfinite(b) & np.isfinite(a) & (a > 0)]] = True
        out[(float(k), bool(c))] = f
    return out


def stale_mask(fresh):
    """Stale = no raw quote this minute and none the minute before (a forward-filled quote at least two minutes old)."""
    return ~fresh & ~np.concatenate([[True], fresh[:-1]])


def chain_matrices(q):
    """Matrix form used by the ETF / index builds: (keys, bid, ask), keys sorted by right then strike, matrices contracts x 390 minutes. Invalid
    quotes (ask <= 0, bid < 0, ask < bid) are blanked before the forward fill. q needs strike, right ('CALL' / 'PUT'), m, bid, ask."""
    q = q[(q.m >= 0) & (q.m < MINUTES)].copy()
    q.loc[(q.ask <= 0) | (q.bid < 0) | (q.ask < q.bid), ["bid", "ask"]] = np.nan
    keys = q[["strike", "right"]].drop_duplicates().sort_values(["right", "strike"]).reset_index(drop=True)
    keys["c"] = np.arange(len(keys))
    q = q.merge(keys, on=["strike", "right"])
    B = np.full((len(keys), MINUTES), np.nan)
    A = np.full((len(keys), MINUTES), np.nan)
    B[q.c.to_numpy(), q.m.to_numpy()] = q.bid.to_numpy()
    A[q.c.to_numpy(), q.m.to_numpy()] = q.ask.to_numpy()
    for X in (B, A):
        X[:] = pd.DataFrame(X.T).ffill().to_numpy().T
    return keys, B, A


def is_sane(bid, ask, floor, frac=0.5):
    """Usable quote: finite, ask > 0 and spread <= max(floor, frac x mid)."""
    bid, ask = np.asarray(bid, float), np.asarray(ask, float)
    mid = 0.5 * (ask + bid)
    with np.errstate(invalid="ignore"):
        return np.isfinite(bid) & np.isfinite(ask) & (ask > 0) & ((ask - bid) <= np.maximum(floor, frac * mid))


def is_tradeable(bid, ask, floor, frac):
    """Entry filter of the strike picker: bid > 0, ask >= bid and spread <= max(floor, frac x mid)."""
    bid, ask = np.asarray(bid, float), np.asarray(ask, float)
    mid = 0.5 * (ask + bid)
    with np.errstate(invalid="ignore"):
        return np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid) & ((ask - bid) <= np.maximum(floor, frac * mid))


def clean_tape(t, floor=0.10, frac=0.5):
    """Trade prints with a valid, uncrossed, sane prevailing quote inside the regular session. Adds sec (seconds after 09:30) and mid."""
    if "call" not in t:
        t = t.assign(call=t.right.astype(str) == "CALL")
    t = t[(t.quote_state == "valid") & (t.ask > 0) & (t.ask >= t.bid)]
    mid = 0.5 * (t.bid + t.ask)
    t = t[(t.ask - t.bid) <= np.maximum(floor, frac * mid)]
    t = t.assign(sec=session_second(t.ts), mid=mid[t.index])
    return t[(t.sec >= 0) & (t.sec < MINUTES * 60)]
