"""Loaders for results/. Set ZDTE_RESULTS to read a results folder somewhere else."""
import os
from pathlib import Path

import pandas as pd

RESULTS = Path(os.environ.get("ZDTE_RESULTS", Path(__file__).resolve().parents[2] / "results"))
SPLIT = pd.Timestamp("2025-06-30")


def _dated(path):
    return pd.read_csv(path, index_col="date", parse_dates=True)


def periods():
    """Series date -> 'train' / 'holdout' / 'forward'."""
    return _dated(RESULTS / "sessions.csv").period


def sessions():
    return _dated(RESULTS / "sessions.csv")


def pool_index():
    return pd.read_csv(RESULTS / "pools" / "pool_index.csv")


def pool(name, part="history"):
    """Daily P&L, sessions x candidates (USD). part = 'history' or 'forward'; None if the file is absent."""
    f = RESULTS / "pools" / f"{name}.{part}.csv.gz"
    return _dated(f) if f.exists() else None


def capital(kind="sized", name="naked_NQ"):
    """Capital per candidate (USD), indexed by column id. kind 'unit': one-unit desk capital (PBO, DSR); 'sized': sized margin
    (returns, drawdowns and ES in Figures 5-8)."""
    return pd.read_csv(RESULTS / "pools" / f"{name}.capital.csv", index_col="column")[f"capital_{kind}_usd"]


def risk_scores(name):
    """risk_score (full history) and risk_score_train per candidate, indexed by column id."""
    return pd.read_csv(RESULTS / "pools" / f"{name}.risk_score.csv", index_col="column")


def books():
    return pd.read_csv(RESULTS / "books" / "book_index.csv")


def named_columns(pool_name):
    """book id -> column id for one pool."""
    b = books()
    return b[b.pool == pool_name].set_index("book").column


def nq_named_returns():
    return _dated(RESULTS / "books" / "nq_named_return_on_margin.csv")


def qqq_s_books(policy="hedge"):
    """QQQ-S01..S10 daily P&L (USD per unit) under one assignment policy."""
    S = _dated(RESULTS / "books" / "qqq_s_ten_policies.csv.gz")
    S = S[[c for c in S.columns if c.endswith(f"|{policy}")]]
    S.columns = [c.split("|")[0] for c in S.columns]
    return S
