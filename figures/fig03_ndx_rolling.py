"""Figure 3. NDX naked top 10 by training Sharpe, one contract per leg: 12-month P&L and worst drawdown by start date.
Reads results/pools/naked_NDX.history.csv.gz and results/books/book_index.csv (labels)."""
import numpy as np

from common import data, rolling_figure, stats

if __name__ == "__main__":
    H = data.pool("naked_NDX")
    tr = (data.periods().reindex(H.index) == "train").to_numpy()
    s = stats.sharpe(H.to_numpy()[tr])
    top = H.columns[np.argsort(-np.nan_to_num(s, nan=-np.inf))[:10]]
    label = {c: b for b, c in data.named_columns("naked_NDX").items()}
    P = H[top].rename(columns=lambda c: label.get(c, c))
    rolling_figure(P[sorted(P.columns)], "fig03_ndx_rolling")
