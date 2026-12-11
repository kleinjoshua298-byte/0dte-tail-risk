# figures/

Each script rebuilds one figure of the paper from `results/` and writes it to `figures/out/`. Tile heatmaps also write their tile values to a `_tiles.csv` beside the image.

```
python figures/make_all.py          # all of them, about 30 s
python figures/fig05_main_charts.py # one
```

| Script | Paper figure | Inputs |
|---|---|---|
| `fig02_qqq_rolling.py` | 2. QQQ-S01…S10: 12-month P&L and worst drawdown by start date (hedge policy) | `books/qqq_s_ten_policies.csv.gz` |
| `fig03_ndx_rolling.py` | 3. NDX top 10 by training Sharpe, same layout | `pools/naked_NDX.history.csv.gz` |
| `fig04_pnl_curves.py` | 4. Hand-picked books against the top 10 / 50 / 200 by risk score | `pools/naked_{NQ,QQQ,NDX,SPY}.*`, `books/book_index.csv` |
| `fig05_main_charts.py` | 5. NQ main charts, train → holdout | `pools/naked_NQ.*` |
| `fig06_named_books.py` | 6. The 13 named NQ books on Figure 5's axes | `pools/naked_NQ.*`, `books/book_index.csv` |
| `fig07_all_strategies.py` | 7. NQ, every strategy meeting both floors | `pools/naked_NQ.*` |
| `fig08_holdout_forward.py` | 8. Figure 5 one period later, holdout → forward | `pools/naked_NQ.*` including the forward file |
| `fig12_13_stress.py` | 12-13. Historical stress test (2008-2025) | public option chains and one-minute bars, run through `reproduce/stress_test.py` (not `make_all.py`); see [../reproduce/DATA.md](../reproduce/DATA.md) |

`common.py` holds the shared parts: style, the NQ per-strategy table, tile grids. The statistics and metrics come from `src/zdte/`.

## Agreement with the paper

- **Figures 2 and 5-8:** identical to the paper, value for value.
- **Figure 3:** the same ten books, and the 12-month P&L panel agrees. The worst-drawdown panel is shallower here (for example NDX-N10: about −$35k against about −$50k). The paper's Figure 3 and its §8 NDX drawdown table were built with a second implementation of the day rules, which sizes the NDX books slightly differently on about two thirds of sessions. Sharpe ratios agree within 0.07; worst drawdowns differ by up to 40 %. The published pool is the series behind the paper's top-10 statistics, which `reproduce/headline.py` matches.
- **Figure 4:** the hand-picked curves and the NQ, NDX and SPY reference curves agree. The paper's QQQ reference curves also rank 20 QQQ strategies that lie outside the 441-strategy grid (seven of them in its top 20); this version ranks the grid only, so its QQQ grey curves differ.

## Not rebuilt here

| Figure | Why |
|---|---|
| 1. Holdout Sharpe by entry window | Needs each candidate's entry-window set and the random-entry twins, which are not published |
| 9. Break-even slippage | Break-even per leg, together with the P&L, would reveal each candidate's credit and so its strike distance |
| 10. Capacity at 10-100 options per leg | Needs the order-book simulation runs |
| 11. Pricing models as trade filters | Needs per-contract model prices |
