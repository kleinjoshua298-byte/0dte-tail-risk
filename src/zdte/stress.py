"""Historical stress test (paper §15): a counterfactual price-path test, not an options backtest.

Each session t takes the at-the-money implied vol of the contract expiring on t, read at the prior close. Two short legs (put and call)
are opened at a window's entry minute and held to the close. A leg stops when the underlying travels k implied moves toward it, where the
window's implied move is IV * sqrt(minutes to close / 390 / 252). The regime is IV / RV20 (20-day close-to-close realised vol), both known
at the prior close. IV is held constant intraday.

Data to connect
  option chains   end-of-day chains, one parquet per year: date, expiration, strike, type, implied_volatility, bid, ask
                  (the free archive cited as [10] in the paper has this layout), plus underlying_prices.parquet: date, close
  minute bars     one-minute bars of the underlying: timestamp (tz-aware), open, high, low, close. Regular-hours minutes are kept.
Windows (name -> entry minute after 09:30 ET), stop distances, eras and shock periods come from a config (config/stress.example.yaml).
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

SESSION_MINUTES = 390


def straddle_iv(price, S, K, T):
    """Vol at which an ATM call + put (r = 0) costs `price`; NaN when no root in [0.001, 5]."""
    def f(v):
        sq = v * np.sqrt(T); d1 = (np.log(S / K) + 0.5 * sq * sq) / sq; d2 = d1 - sq
        return S * norm.cdf(d1) - K * norm.cdf(d2) + K * norm.cdf(-d2) - S * norm.cdf(-d1) - price
    try:
        return brentq(f, 1e-3, 5.0)
    except ValueError:
        return np.nan


def rth_minutes(bars, tz="America/New_York"):
    """Keep regular-hours minutes; adds ts (local, naive), m (0 = 09:30) and date."""
    t = bars.copy()
    t["ts"] = pd.to_datetime(t["timestamp"]).dt.tz_convert(tz).dt.tz_localize(None)
    m = t.ts.dt.hour * 60 + t.ts.dt.minute - 570
    t = t[(m >= 0) & (m < SESSION_MINUTES)].assign(m=m)
    t = t[["ts", "m", "open", "high", "low", "close"]].sort_values("ts").drop_duplicates("ts")
    t["date"] = t.ts.dt.normalize().astype("datetime64[ns]")
    return t


def prior_close_iv(chain_files, underlying, front_proxy_through=None, placeholder_below=0.05):
    """{expiry session: ATM IV of the contract expiring that session, at the previous session's close}.

    front_proxy_through: last year (int) in which next-session expiries are too sparse; there the front expiry at least 3 calendar days
    out stands in (flagged src='front'). IVs below `placeholder_below` are recomputed from the ATM straddle mid.
    """
    U = underlying if isinstance(underlying, pd.DataFrame) else pd.read_parquet(underlying, columns=["date", "close"])
    spot = dict(zip(U.date.astype(str).str[:10], U.close))
    rows = []
    for f in sorted(chain_files):
        d = pd.read_parquet(f, columns=["date", "expiration", "strike", "type", "implied_volatility", "bid", "ask"])
        days = sorted(d.date.unique()); nxt = dict(zip(days[:-1], days[1:]))
        d = d[(d.implied_volatility > 0) & (d.ask > 0)]
        nd = d[d.expiration == d.date.map(nxt)]
        year = str(pd.Timestamp(days[0]).year) if days else ""
        if front_proxy_through is not None and year and int(year) <= int(front_proxy_through):
            d = d[pd.to_datetime(d.expiration) >= pd.to_datetime(d.date) + pd.Timedelta(days=3)]
            front = d.groupby("date").expiration.transform("min")
            nd = d[(d.expiration == front) & ~d.date.isin(nd.date)]
            nd = nd.assign(true_exp=nd.expiration, expiration=nd.date.map(nxt)).dropna(subset=["expiration"])
            nd["src"] = "front"
        else:
            nd = nd.assign(src="next-day", true_exp=nd.expiration)
        for (dt, ex), g in nd.groupby(["date", "expiration"]):
            S = spot.get(dt)
            if S is None:
                continue
            K = g.strike.iloc[(g.strike - S).abs().argmin()]
            x = g[g.strike == K]
            if x.type.str.lower().nunique() < 2:
                continue
            v = x.implied_volatility.mean()
            if v < placeholder_below:
                T = (pd.Timestamp(x.true_exp.iloc[0]) - pd.Timestamp(dt)).days * 24.0 / 8760
                mid = (0.5 * (x.bid + x.ask)).sum()
                v = straddle_iv(mid, S, K, T) if T > 0 and mid > 0 else np.nan
                v = v if v == v else 0.0
            rows.append(dict(date=pd.Timestamp(ex), iv=v, iv_from=dt, spot_prev=S, src=g.src.iloc[0]))
    return pd.DataFrame(rows)


def chain_files(directory, first_year=None, last_year=None):
    fs = sorted(glob.glob(os.path.join(directory, "options_*.parquet")))
    yr = lambda f: int(os.path.basename(f)[8:12])
    return [f for f in fs if (first_year is None or yr(f) >= first_year) and (last_year is None or yr(f) <= last_year)]


def rv20(bars, window=20):
    """Annualised close-to-close realised vol over the previous `window` sessions (known at the prior close)."""
    closes = bars.groupby("date").close.last()
    lr = np.log(closes / closes.shift(1))
    return (lr.rolling(window).std().shift(1) * np.sqrt(252)).rename("rv20")


def first_hit(excursion, open_excursion, barrier):
    """(stopped, gap): gap = the stop minute opened beyond the barrier."""
    hit = np.nonzero(excursion >= barrier)[0]
    if not len(hit):
        return False, False
    return True, bool(open_excursion[hit[0]] >= barrier)


def window_outcome(day, iv, minute, ks):
    """One session's path from `minute` to the close, in units of the window's implied move."""
    p = day.iloc[minute:]; e = p.open.iloc[0]
    s = iv * np.sqrt((SESSION_MINUTES - minute) / SESSION_MINUTES / 252)
    up = np.log(p.high.to_numpy() / e) / s; dn = -np.log(p.low.to_numpy() / e) / s
    up_o = np.log(p.open.to_numpy() / e) / s; dn_o = -up_o
    c = np.log(np.r_[e, p.close.to_numpy()])
    r = dict(z=np.log(p.close.iloc[-1] / e) / s, vr=(np.diff(c) ** 2).sum() / s ** 2, mae=max(up.max(), dn.max()), upx=up.max(), dnx=dn.max())
    for k in ks:
        cs, cg = first_hit(up, up_o, k); ps, pg = first_hit(dn, dn_o, k)
        r[f"k{k}_stops"] = int(cs) + int(ps); r[f"k{k}_gaps"] = int(cg) + int(pg)
    return r


def label_eras(dates, eras):
    out = pd.Series("", index=dates.index)
    for lab, a, b in eras:
        out[(dates >= a) & (dates <= b + "-12-31")] = lab
    return out


def simulate_days(bars, iv, cfg):
    """One row per session: IV, RV20, IV/RV bucket, era, and per window z / vr / mae / upx / dnx / stops / gaps at each k."""
    s = cfg["stress"]; windows, ks = s["windows"], tuple(s["ks"])
    IV = iv.copy(); IV["date"] = IV.date.astype("datetime64[ns]")
    IV = IV.merge(rv20(bars, s.get("rv_window", 20)), left_on="date", right_index=True).dropna()
    IV = IV[IV.iv >= s.get("iv_floor", 0.05)]
    rows = []
    for d, g in bars[bars.date.isin(set(IV.date))].groupby("date"):
        if len(g) < s.get("min_bars", 380):
            continue
        g = g.set_index("m").reindex(range(SESSION_MINUTES)).ffill()
        v = IV.loc[IV.date == d].iloc[0]
        r = dict(date=d, iv=v.iv, rv20=v.rv20)
        for w, m0 in windows.items():
            r.update({f"{w}_{k}": x for k, x in window_outcome(g, v.iv, m0, ks).items()})
        rows.append(r)
    D = pd.DataFrame(rows); D["ratio"] = D.iv / D.rv20
    q = D.ratio.quantile(s.get("bucket_quantiles", [.25, .75, .95])).to_numpy()
    D["bucket"] = pd.cut(D.ratio, [-np.inf, *q, np.inf], labels=s.get("bucket_labels", ["low <25%", "mid 25-75%", "high 75-95%", "extreme >95%"]))
    D["era"] = label_eras(D.date, s["eras"])
    return D, q


def summarize(D, cfg):
    s = cfg["stress"]; ks = tuple(s["ks"]); res = []
    for w in s["windows"]:
        for era in ["all"] + [e[0] for e in s["eras"]]:
            sub = D if era == "all" else D[D.era == era]
            for b, g in [("all", sub)] + list(sub.groupby("bucket", observed=True)):
                if not len(g):
                    continue
                row = dict(window=w, era=era, bucket=b, n=len(g), ratio_med=g.ratio.median(), iv_med=g.iv.median(), vr_med=g[f"{w}_vr"].median(),
                           itm_128=(g[f"{w}_z"].abs() > 1.28).mean(), mae_p95=g[f"{w}_mae"].quantile(.95))
                for k in ks:
                    st = g[f"{w}_k{k}_stops"]
                    row[f"k{k}_stop_leg"] = st.sum() / (2 * len(g)); row[f"k{k}_both"] = (st == 2).mean()
                    row[f"k{k}_units"] = (2 - 2 * st).mean()
                    row[f"k{k}_gap_share"] = g[f"{w}_k{k}_gaps"].sum() / max(st.sum(), 1)
                res.append(row)
    return pd.DataFrame(res)


def stop_share(g, window, k):
    """Share of legs stopped at distance k (any k, from the stored per-side maximum excursions)."""
    return ((g[f"{window}_upx"] >= k).mean() + (g[f"{window}_dnx"] >= k).mean()) / 2


def calibrate_k(base, window, target, grid=(0.5, 3.0, 501)):
    """Stop distance at which `base` sessions stop `target` of legs (nearest grid point)."""
    ks = np.linspace(*grid)
    rate = np.array([stop_share(base, window, k) for k in ks])
    return ks[np.argmin(np.abs(rate - target))]


def breakeven(W, L):
    """Stop rate per leg at which a book with average surviving leg W and stopped leg L (< 0) earns zero."""
    return W / (W - L)


def outcome_table(D, window, k, periods, W, L):
    """Per period: share of sessions with 0 / 1 / 2 legs stopped, share of legs stopped, expected $ per session at legs W / L."""
    pnl = np.array([2 * W, W + L, 2 * L]); rows = []
    for lab, a, b in periods:
        g = D[(D.date >= a) & (D.date <= b)]
        n = (g[f"{window}_upx"] >= k).astype(int).to_numpy() + (g[f"{window}_dnx"] >= k).astype(int).to_numpy()
        sh = np.array([(n == o).mean() for o in (0, 1, 2)])
        rows.append(dict(period=lab, sessions=len(g), none=sh[0], one=sh[1], both=sh[2], legs=n.mean() / 2, usd=sh @ pnl))
    return pd.DataFrame(rows)


def moment_stats(x):
    z = (x - x.mean()) / x.std()
    return dict(skew=(z ** 3).mean(), kurt=(z ** 4).mean() - 3, lo2=(z < -2).mean(), hi2=(z > 2).mean())
