"""Day rules: one multiplier per session and leg, built only from information available before the leg's entry.

size  log(implied move / trailing realised move) is z-scored against a trailing window that ends the previous session; the
      multiplier is clip(exp(-slope * z), lo, hi). Rich days trade smaller.
tilt  for legs in the tilted windows, the side the index has moved toward since the open (calls after an up move, puts after a
      down move) is scaled by `threatened`, the other side by `other`.
fomc  on FOMC statement days only the exempt windows trade.

Every minute, window, threshold and weight comes from a config (see config/rules.example.yaml; its values are placeholders).
The rolling statistics run over the root's own session history. A target date without inputs is neutral: size 1, no tilt.
The paper's skip rule is not part of this release.

Inputs
  entries  one row per session and minute: date, m (minutes after 09:30 ET), S (spot), straddle (ATM call + put mid),
           ret_sofar (log return since the 09:30 print). Parquet or CSV. Rows are needed only at the configured minutes.
  days     one row per session: date, rv_day (sqrt of the sum of squared one-minute log returns, 09:30-16:00).
  fomc     FOMC statement dates, e.g. config/fomc_dates.csv.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SESSION_MINUTES = 390


def load_config(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_fomc(path):
    return pd.DatetimeIndex(pd.to_datetime(pd.read_csv(path).iloc[:, 0]))


def _dated(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    return df


def implied_move(entries, minute, index):
    """ATM straddle / spot at `minute`, first row per session, aligned to `index` (NaN where missing)."""
    e = _dated(entries)
    x = e[e.m == minute].groupby("date").agg(S=("S", "first"), straddle=("straddle", "first"))
    return (x.straddle / x.S).reindex(index)


def trailing_rv(rv_day, window, min_periods):
    """Root-mean-square daily realised move over the previous `window` sessions."""
    return np.sqrt((rv_day.shift(1) ** 2).rolling(window, min_periods=min_periods).mean())


def causal_z(x, window, min_periods):
    """z-score of each value against the trailing window that ends the session before."""
    r = x.rolling(window, min_periods=min_periods)
    return (x - r.mean().shift(1)) / r.std().shift(1)


def size_multiplier(move, rv_day, cfg, minutes=SESSION_MINUTES):
    """Size from the implied / realised ratio. move and rv_day share one session index."""
    c = cfg["size"]
    rv = trailing_rv(rv_day, c["rv_window"], c["rv_min_periods"])
    remaining = np.sqrt((minutes - c["minute"]) / minutes)
    lr = np.log(move / c.get("straddle_to_move", 0.798) / (rv * remaining))
    z = causal_z(lr, c["z_window"], c["z_min_periods"])
    lo, hi = c["clip"]
    return pd.Series(np.round(np.nan_to_num(np.clip(np.exp(-c["slope"] * z), lo, hi), nan=1.0), c.get("round", 3)), index=move.index), z


def up_since_open(entries, minute, dates):
    """True where the index is above its 09:30 print at `minute`; False where unknown."""
    e = _dated(entries)
    return e[e.m == minute].groupby("date").ret_sofar.first().reindex(dates).fillna(0).to_numpy() > 0


@dataclass
class RuleInputs:
    dates: pd.DatetimeIndex
    size: np.ndarray
    up: dict = field(default_factory=dict)
    fomc: np.ndarray = None
    z: np.ndarray = None


def rule_inputs(entries, days, cfg, dates=None, fomc_dates=(), history=None):
    """Size, tilt direction and FOMC flags for `dates`.

    history: the sessions the rolling windows run over; default every session in `days`. Passing the target dates instead
    shortens the windows whenever the target list has gaps, so leave it at the default unless replicating such a series.
    """
    d = _dated(days).drop_duplicates("date").set_index("date").sort_index()
    hist = d.index if history is None else pd.DatetimeIndex(pd.to_datetime(history))
    dates = hist if dates is None else pd.DatetimeIndex(pd.to_datetime(dates))
    rv_day = d.rv_day.reindex(hist)
    size, z = size_multiplier(implied_move(entries, cfg["size"]["minute"], hist), rv_day, cfg)
    pick = lambda s, fill: s.reindex(dates).astype(float).fillna(fill).to_numpy()
    up = {w: up_since_open(entries, m, dates) for w, m in cfg["tilt"]["windows"].items()}
    fomc = np.isin(dates, pd.DatetimeIndex(pd.to_datetime(list(fomc_dates))))
    return RuleInputs(dates, pick(size, 1.0), up, fomc, pick(z, np.nan))


def leg_weight(R, side, window, cfg, use=("size", "tilt", "fomc")):
    """Daily multiplier of one leg. side 'put' or 'call'; window a window name from the book config."""
    w = np.asarray(R.size, float) if "size" in use else np.ones(len(R.dates))
    t = cfg["tilt"]
    if "tilt" in use and window in R.up:
        threatened = R.up[window] if side == "call" else ~R.up[window]
        w = w * np.where(threatened, t["threatened"], t["other"])
    if "fomc" in use and window not in cfg["fomc"]["exempt_windows"]:
        w = np.where(R.fomc, 0.0, w)
    return w


def book_pnl(leg_pnl, R, cfg, use=("size", "tilt", "fomc")):
    """Daily P&L of a book: leg_pnl maps (side, window) to the unit leg's daily P&L on R.dates."""
    p = np.zeros(len(R.dates))
    for (side, window), x in leg_pnl.items():
        p += leg_weight(R, side, window, cfg, use) * np.asarray(x, float)
    return p
