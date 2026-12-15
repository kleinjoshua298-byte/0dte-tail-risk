# Containing 0DTE Tail Risk: results package

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25218031.svg)](https://doi.org/10.5281/zenodo.25218031)

Results data and reproduction code for Klein (2026), *Containing 0DTE Tail Risk: Stop-Managed Selling of Far Out-of-the-Money Options*, working paper, [doi.org/10.5281/zenodo.24942066](https://doi.org/10.5281/zenodo.24942066).

This code and data: [doi.org/10.5281/zenodo.25218031](https://doi.org/10.5281/zenodo.25218031) (all versions; v1.0.0 is [10.5281/zenodo.25218032](https://doi.org/10.5281/zenodo.25218032)).

This release contains the daily P&L of every candidate strategy the paper scores. That is enough to recompute its selection and overfitting statistics without any market data. Strategy parameters (day-rule thresholds, entry times, strike distances) are withheld, as in the paper, so candidates are identified by anonymous column ids.

## Contents

| Path | What it is |
|---|---|
| `results/` | Anonymised daily P&L: ten candidate pools, the named books, the session calendar. See [results/README.md](results/README.md) |
| `src/zdte/` | Statistics: `stats.py` (Sharpe, PSR, DSR, zero-edge search distribution, simulated DSR, CSCV/PBO), `metrics.py` (the paper's risk-table and heatmap metrics), `score.py` (the five specialised risk ratios and the 1-100 risk score), `data.py` (loaders for `results/`). See [Where each statistic is computed](#where-each-statistic-is-computed) |
| `src/zdte/` | Engine: `pricing.py` (Black-Scholes, implied vol, put-call-parity spot), `quotes.py` (one-minute quotes to chains, quote-quality masks, trade-tape cleaning), `legs.py` (strike picker, quote and tape stops, naked / physically settled / spread exits, wing pickers, marked curves), `margin.py` (Reg-T, SPAN-style scan, spread requirement, sized capital), `liquidity.py` (depth walk, depleting book, sliced / streamed / jittered entries, stress exits), `hedge.py` (futures tape fills, sticky-strike greeks, hedge weights and P&L, trailing beta). See [src/README.md](src/README.md) |
| `src/zdte/day_rules.py` | Day rules (implied/realised sizing, morning-move tilt, FOMC exemptions; the skip rule is not included): structure only, every minute, window, threshold and weight read from `config/rules.yaml` |
| `src/zdte/stress.py`, `reproduce/stress_test.py`, `figures/fig12_13_stress.py` | §15 historical stress test (2008-2025) end to end from public data: prior-close IV, price-path stops, regime / era tables, calibrated stop distance, breakeven table, Figures 12-13. See [reproduce/DATA.md](reproduce/DATA.md) |
| `config/` | `rules.example.yaml`, `books.example.yaml`, `stress.example.yaml`, `paths.example.yaml` (placeholder values) and `fomc_dates.csv`. See [config/README.md](config/README.md) |
| `tests/` | Unit tests of the engine, day rules, risk ratios and score on synthetic data (`pytest`) |
| `figures/` | One script per paper figure that can be rebuilt from `results/` (Figures 2-8) or from public data (Figures 12-13). See [figures/README.md](figures/README.md) |
| `reproduce/headline.py` | Recomputes the headline statistics from `results/` and checks them against the paper |
| `reproduce/expected.json` | The paper's reported values and the tolerance used for each check |
| `RISK-RATIOS.md` | Source reference and exact formula of each risk ratio (the twelve standard and five specialised ratios of §7-8) |
| `KNOWN-ISSUES.md` | Where this package differs from the paper, and documented caveats in the underlying data |
| `CITATION.cff` | How to cite |

## Where each statistic is computed

| Paper | Statistic | Code |
|---|---|---|
| §6 | Annualised Sharpe ratio (×√252, population standard deviation) | `stats.sharpe` |
| §6 | Probabilistic Sharpe ratio | `stats.psr` |
| §6, eq. 4 | Deflated Sharpe ratio; expected maximum of N normals | `stats.dsr`, `stats.expected_max` |
| §6 | Zero-edge search distribution (best Sharpe of the pool after demeaning); simulated DSR | `stats.null_best_sharpe`, `stats.simulated_dsr` |
| §6 | CSCV probability of backtest overfitting (16 blocks, 12,870 splits), by Sharpe or mean return | `stats.pbo` |
| §7-8 | The twelve standard risk fields: STARR, Kappa-3, Kappa-4, tail ratio, gain-to-pain (daily and monthly), Omega, Burke, Martin, rolling Sterling (median and 10th percentile), recovery, Treynor, R². Also annual return, MAR, ES 5 %, maximum drawdown, longest time under water, beta | `metrics.table_metrics` |
| §8 | The five specialised ratios: Ziemba, Kazemi, Shadow Martin (with the shadow ulcer), Regime DD, TRPER (with the IV skew slope) | `score.ziemba`, `score.kazemi`, `score.shadow_martin` / `score.shadow_ulcer`, `score.regime_dd`, `score.trper` / `score.skew_slope`; all at once: `score.specialised_metrics` |
| §8 | The 1-100 risk score (return 45 %, efficiency 30 %, safety 25 %) and the train → holdout consistency factor; the train-only score drops that factor | `score.score`, `score.consistency`; field groups `score.RETURN_FIELDS`, `EFFICIENCY_FIELDS`, `RISK_FIELDS` |
| Figures 4-8 | Heatmap and ranking fields (Sortino, Calmar, ulcer, ES 1 %/5 %, Rachev, months positive, win rate, payoff, streaks, Kelly, ...) | `metrics.pool_metrics` |
| Figures 5-8 | Published risk scores per naked-pool strategy (full history and train-only) | data: `results/pools/<naked pool>.risk_score.csv` |

Sources and formulas of every risk ratio: [RISK-RATIOS.md](RISK-RATIOS.md).

The standard fields, the Sharpe-based statistics and PBO can be recomputed from `results/` alone, and `reproduce/headline.py` does so. The five specialised ratios also need inputs this release does not publish: each day's worst intraday mark, the opening implied move, the IV skew slope at the entry minutes, and the per-fill cost. The score is therefore published as data, and `score.score` documents and implements the recipe. The score is a rank across a population of strategies, so the same strategy scores differently in a different population. `score.py` was checked against the paper's private scoring code: identical scores on the 210 strategies of §8 and on every published risk score.

## Reproduce

```
pip install -r requirements.txt
python reproduce/headline.py
python figures/make_all.py
python -m pytest tests
```

`headline.py` runs in a few minutes; the 12,870-split CSCV and the 2,000-draw bootstrap take most of the time. It prints:

1. For each pool, the top 10 strategies by training Sharpe ratio (training period ends 2025-06-30): their median training, holdout and full-sample Sharpe ratios. Where a forward test exists, also their median forward Sharpe ratio, the number of them profitable on the 54 forward sessions, and their median daily P&L in each period.
2. For the 450-strategy NQ naked pool:
   - the best and tenth-best training Sharpe ratios;
   - a zero-edge search distribution of the best Sharpe ratio (each strategy de-meaned, whole trading days resampled);
   - the Deflated Sharpe Ratio at N = 450 for the named NQ books;
   - CSCV probability of backtest overfitting (16 blocks, all 12,870 splits), ranked by Sharpe ratio and by mean return, on the whole sample and on training data.
3. The forward result of the 13 named NQ books.
4. The median risk metrics of the ten QQQ credit-spread books (QQQ-S01…S10, hedge policy): Sharpe, STARR, Kappa 3 and 4, tail ratio, gain-to-pain, Omega, Burke, Martin, MAR, R².
5. A comparison against the paper. All 61 checks pass:
   - Sharpe ratios agree to within 0.01. A 0.02 tolerance absorbs the paper's two-decimal rounding.
   - Dollar figures agree to within $0.50.
   - The mean-return PBO is 0.067 against the paper's 0.068, because the published P&L is rounded to cents.

Sharpe ratios are annualised as mean / standard deviation × √252, on daily P&L.

### Historical stress test (§15)

It needs two public datasets downloaded first (see [reproduce/DATA.md](reproduce/DATA.md)) and two config files:

```
cp config/paths.example.yaml config/paths.yaml     # set DATA_ROOT to where the downloads are
cp config/stress.example.yaml config/stress.yaml   # entry minutes are placeholders
python reproduce/stress_test.py
```

## Requirements

Python 3.10+, numpy, pandas, scipy; matplotlib for the figures; pyarrow to read parquet quote files; PyYAML for the config; pytest for the tests.

## Licence

Code: MIT ([LICENSE](LICENSE)). Data in `results/`: CC BY 4.0 ([results/LICENSE](results/LICENSE)).

## Not investment advice

All results come from backtests and a 54-session paper-trading forward test on recorded quotes. No trades were executed with real money.
