# results/stress

Inputs to `reproduce/stress_test.py` that come from the paper's backtest. See [reproduce/DATA.md](../../reproduce/DATA.md).

| File | Columns |
|---|---|
| `breakeven_inputs.csv` | `book` (QQQ-S01..S10, as in the paper), `stop_rate` (share of legs stopped), `W`, `L` (average surviving and stopped leg, USD per spread) |
| `backtest_daily.csv` | `date`, `QQQ_pnl`, `QQQ_oc`, `SPY_pnl`, `SPY_oc` (median daily P&L of the ten books in USD; open-to-close move as a fraction) |
