# Public data for the historical stress test (paper §15)

`reproduce/stress_test.py` runs end to end on two free datasets. Neither is redistributed here; download them yourself and check their terms.

| Data | Where | What the script needs |
|---|---|---|
| End-of-day option chains, SPY 2008-2025 and QQQ 2011-2025 (Dubach's options-dataset-hist, ref. [10] in the paper, MIT licence) | github.com/anahatsingh-ui/options-dataset-hist (preservation mirror; the original repository is no longer online) | the `qqq/` and `spy/` folders as downloaded: `options_<year>.parquet` and `underlying_prices.parquet` |
| One-minute US equity bars, 1992 onward (sourced from Finnhub) | huggingface.co/datasets/mito0o852/OHLCV-1m | one parquet per ticker with `timestamp` (tz-aware), `open`, `high`, `low`, `close`. The monthly files hold every ticker: filter `ticker == "QQQ"` (and `"QQQQ"` before 2011-03) and `"SPY"`, months 2007-11 to 2025-12, and concatenate |

Set `DATA_ROOT` in `config/paths.yaml`; the per-ticker paths below it are in `config/stress.yaml` (`tickers:`).

`results/stress/` holds the two inputs that come from the paper's private backtest:
- `breakeven_inputs.csv`: for each of the ten QQQ books, stop rate per leg (4 decimals), average surviving leg `W` and average stopped leg `L` (USD per spread, after wing and fees, no day rules).
- `backtest_daily.csv`: per backtest session, the median daily P&L of the ten books (day rules on, 0 on skip days) for QQQ and for the same ten configurations on SPY, and each ticker's open-to-close move. Used by Figure 13, left.

The entry minutes of the two afternoon windows are withheld, like every entry time in the paper. With the placeholder minutes in `stress.example.yaml` the script runs the paper's method but does not reproduce the paper's numbers. The NQ era bootstrap at the end of §15 needs leg-level book data and is not included.
