"""Futures delta hedges of a short option book: futures tape fills, sticky-strike greeks on stale quotes, hedge weights and hedge P&L.

A futures tape is the day's trade prints (timestamp, price, size). Hedge contracts H = sum(W x q x delta x mult x S) x beta / (futures mult x F):
dollar delta matched, beta = 1 for the book's own index future and the trailing minimum-variance beta for a cross future. Positions round to the
lot (1 full contract, or 0.1 = one micro) and are flat at the last minute."""
import numpy as np
import pandas as pd

from .pricing import bs_price, iv_and_delta, year_fraction
from .quotes import MINUTES, stale_mask


class FuturesTape:
    """Trade prints of one future for one session. last[t] = last trade at or before the start of minute t."""

    def __init__(self, timestamp, price, size, min_prints=1000):
        ts = pd.to_datetime(pd.Series(timestamp), utc=True).dt.tz_convert("America/New_York")
        sec = ((ts.dt.hour - 9) * 3600 + (ts.dt.minute - 30) * 60 + ts.dt.second + ts.dt.microsecond / 1e6).to_numpy()
        o = np.argsort(sec, kind="stable")  # prints in time order (searches below assume it)
        sec, price, size = sec[o], np.asarray(price, float)[o], np.asarray(size, float)[o]
        keep = (sec >= -60) & (sec <= MINUTES * 60 + 60)
        self.sec, self.px = sec[keep], price[keep]
        sz = size[keep]
        self.ok = len(self.sec) > min_prints
        if self.ok:
            self.cs = np.concatenate([[0.0], np.cumsum(sz)])
            self.cpv = np.concatenate([[0.0], np.cumsum(sz * self.px)])
            self.last = np.array([self.px[max(int(np.searchsorted(self.sec, t * 60, side="right")) - 1, 0)] for t in range(MINUTES)])

    def fill(self, t, qty):
        """VWAP from 1 s after the decision at minute t until 2 x qty has printed, and our share of the volume printed in the next 10 s."""
        i0 = int(np.searchsorted(self.sec, t * 60 + 1.0))
        if i0 >= len(self.sec):
            return self.px[-1], np.nan
        i1 = min(max(int(np.searchsorted(self.cs, self.cs[i0] + 2 * qty)), i0 + 1), len(self.sec))
        vw = (self.cpv[i1] - self.cpv[i0]) / max(self.cs[i1] - self.cs[i0], 1e-9)
        j10 = int(np.searchsorted(self.sec, t * 60 + 11.0))
        return vw, qty / max(self.cs[j10] - self.cs[i0], 1.0)


def underlying_from_future(parity_path, future_last):
    """Option underlying driven by the future's last trade, scaled by the day's median (parity spot / future) ratio. NaN when no ratio exists."""
    ratio = float(np.nanmedian(parity_path / future_last)) if np.isfinite(parity_path).any() else np.nan
    return future_last * ratio


def sane_for_greeks(bid, ask, floor):
    """Uncrossed quote with spread <= max(floor, 50 % of mid)."""
    with np.errstate(invalid="ignore"):
        return np.isfinite(bid) & np.isfinite(ask) & (ask >= bid) & ((ask - bid) <= np.maximum(floor, 0.25 * (ask + bid)))


def sticky_strike(bid, ask, fresh, underlying, strike, call, floor, fallback_vol=0.3):
    """Per-minute greeks of one contract on stale-aware quotes. A minute is usable when the quote is sane, not stale and fresh; its IV comes from
    the mid on the live underlying. Other minutes carry the last usable IV (back-filled before the first; fallback_vol if none) and are priced by
    the model. Returns (delta, mid or model price, sane-and-not-stale mask, stale mask)."""
    stale = stale_mask(fresh)
    sn = sane_for_greeks(bid, ask, floor) & ~stale
    live = np.where(sn & fresh, 0.5 * (bid + ask), np.nan)
    T = year_fraction(np.arange(MINUTES))
    iv = np.full(MINUTES, np.nan)
    ok = np.isfinite(live) & (live > 0)
    if ok.any():
        iv[ok] = iv_and_delta(live[ok], underlying[ok], np.full(ok.sum(), strike), T[ok], np.full(ok.sum(), call))[0]
    iv = pd.Series(iv).ffill().bfill().fillna(fallback_vol).to_numpy()
    model, delta = bs_price(underlying, strike, T, iv, call)
    return np.nan_to_num(delta), np.where(np.isfinite(live), live, model), sn, stale


def loss_share(mid, credit, k):
    """Share of the way from the credit to the stop (k x credit), clipped to [0, 1]."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.clip(np.nan_to_num((mid - credit) / (credit * (k - 1)), nan=0.0), 0, 1)


def hedge_weights(kind, open_, stuck=None, insane=None, crisis=None, loss=None, steepness=3.0):
    """Legs x minutes weights. dh: every open leg; exp: open x expm1(s L) / expm1(s); cb_leg: open legs whose stop has triggered but not filled,
    or whose quote is not sane / stale; cb_all: cb_leg plus every open leg in a fast-move minute."""
    if kind == "dh":
        return open_.astype(float)
    if kind == "exp":
        return open_ * (np.expm1(steepness * loss) / np.expm1(steepness))
    W = (open_ & (stuck | insane)).astype(float)
    if kind == "cb_all":
        W = np.maximum(W, open_ * crisis[None, :])
    return W


def hedge_contracts(dollar_delta, weights, beta, fut_mult, fut_price):
    """Futures contracts per minute: weighted dollar delta (per 100 % move) x beta / futures notional."""
    return (weights * dollar_delta).sum(0) * beta / (fut_mult * fut_price)


def hedge_pnl(H, tape, crisis, lot, fut_mult, tick=0.25, fee_full=2.20, fee_micro10=6.20):
    """Hedge P&L of target positions H (contracts per minute), rounded to `lot` and flat at the last minute. Two fills: bar = the minute's last
    trade +- 1 tick (2 ticks in a fast-move minute); tape = tape VWAP (FuturesTape.fill) +- 1 tick. Fees per side: fee_full per contract, fee_micro10
    per 10 micros. Returns (bar $, tape $, contracts traded, max participation)."""
    H = np.round(H / lot) * lot
    H[MINUTES - 1:] = 0.0
    fee = fee_full if lot >= 1 else fee_micro10
    dH = np.diff(np.concatenate([[0.0], H[:MINUTES]]))
    tr = np.flatnonzero(np.abs(dH) > 1e-9)
    if not len(tr):
        return 0.0, 0.0, 0.0, 0.0
    slip = tick * (1 + crisis.astype(float))
    bar = -np.sum(dH[tr] * (tape.last[tr] + np.sign(dH[tr]) * slip[tr])) * fut_mult - np.abs(dH[tr]).sum() * fee
    c = mp = 0.0
    for t in tr:
        p, part = tape.fill(int(t), abs(dH[t]))
        c -= dH[t] * (p + np.sign(dH[t]) * tick) * fut_mult
        mp = max(mp, part if np.isfinite(part) else 0.0)
    return bar, c - np.abs(dH[tr]).sum() * fee, float(np.abs(dH[tr]).sum()), mp


def day_covariance(last_a, last_b):
    """Sums of products of 1-minute log returns of two futures over one session: (cov, var a, var b)."""
    ra, rb = np.diff(np.log(last_a)), np.diff(np.log(last_b))
    return float(np.sum(ra * rb)), float(np.sum(ra * ra)), float(np.sum(rb * rb))


def trailing_beta(daily, window=20, min_days=5):
    """Minimum-variance beta of future a on future b from a date-sorted frame of day_covariance sums (columns c, va, vb), over the previous
    `window` sessions (today excluded): beta_a_on_b = sum c / sum vb."""
    roll = daily[["c", "va", "vb"]].rolling(window, min_periods=min_days).sum().shift(1)
    return roll.c / roll.vb
