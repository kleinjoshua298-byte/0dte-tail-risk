# results/

All files are CSV; `.csv.gz` files are gzip-compressed (pandas reads them directly). Dates are trading sessions, `YYYY-MM-DD`.

## Periods

`sessions.csv`: `date, period, nq_forward_source`
- `period` is `train` (2023-06-20 to 2025-06-30), `holdout` (2025-07-01 to 2026-09-18) or `forward` (2026-09-21 to 2026-12-04, 54 sessions).
- `nq_forward_source` is the quote source of each NQ forward session (`Schwab` recording or `Databento`); it is blank outside the NQ forward.

## Candidate pools: `pools/`

| File | Content |
|---|---|
| `pool_index.csv` | One row per pool: structure, product, unit, number of candidates, first and last history session, forward coverage |
| `<pool>.history.csv.gz` | Rows = sessions, columns = candidates (`c0001`…). Daily P&L with the paper's four day rules applied |
| `<pool>.forward.csv.gz` | Same columns, forward sessions (naked pools and `spread_QQQ`) |
| `naked_NQ.capital.csv` | `column, capital_unit_usd, capital_sized_usd`. Unit capital: the 95th percentile of the daily peak margin of one unit, the basis of the NQ DSR and the return-ranked CSCV (§6). Sized margin: the same percentile for the position actually held each day (every leg times its day multiplier), the basis of the returns, drawdowns and expected shortfall in Figures 5-8. Daily return = P&L / capital |
| `<naked pool>.risk_score.csv` | `column, risk_score, risk_score_train, risk_rank` for the five naked pools. `risk_score`: the paper's 1-100 risk score on the full history. `risk_score_train`: the same score recomputed on training data only (Figures 5-8). `risk_rank`: the order Figure 4 ranks by (score descending; ties broken in the paper's internal order) |

Pools (the paper's §4 grids):

| Pool | Candidates | Unit |
|---|---|---|
| `naked_QQQ`, `naked_SPY`, `naked_NDX`, `naked_SPX` | 441 each | USD per contract |
| `naked_NQ` | 450 | USD per NDX-equivalent (5 NQ options) |
| `spread_QQQ`, `spread_SPY`, `spread_NDX`, `spread_SPX`, `spread_NQ` | 1,080 each | USD per contract (NQ: per NDX-equivalent) |

Notes:
- **Column ids:** shuffled within each pool. They carry no information about a candidate's parameters. The same id refers to the same candidate in the history and forward files of a pool.
- **Coverage:** NDX history omits the monthly AM-settled expiries (794 sessions). SPX history starts 2025-02-25.
- **`spread_QQQ` sources:** the history is the scored grid, and the forward is the frozen forward run. The two builds of the shared history agree to within $0.26 per day.

## Named books: `books/`

| File | Content |
|---|---|
| `book_index.csv` | `book, pool, column, selected_by, figure4`: the paper's named books (NQ-N01…N13, NDX-N01…N12, QQQ-N, SPY-N, SPX-N) and their pool column. `selected_by` (NQ books): `desk`, `sharpe_table` (§9) or `return_weighted` (§11), as coloured in Figure 6. `figure4`: plot order of the hand-picked curves in Figure 4 (0 = not drawn) |
| `nq_named_return_on_margin.csv` | NQ-N01…N13, daily return as a fraction of sized margin, history and forward |
| `qqq_s_ten_policies.csv.gz` | QQQ-S01…S10 (the §8 QQQ credit-spread books) on the physically settled basis. Columns are `<book>\|<policy>`, with seven assignment policies: `settle` (cash-settled equivalent), `hedge`, `hedge_adverse`, `overnight_close`, `overnight_adverse`, `ah_flat_close`, `ah_flat_adverse` |
| `qqq_spread_reopt_top10_policies.csv.gz` | The re-optimised QQQ spread top 10 (training-Sharpe top 10 of the 1,080) on the same basis, anonymous ids `r01`…`r10` |

## Stress-test inputs: `stress/`

Two inputs to the §15 stress test that come from the backtest (per-book stop rates and average legs; the median daily P&L of the ten books). See [stress/README.md](stress/README.md).

## Not included

- Quotes, trades or any other market data. Vendor licences do not allow redistribution; the sources are listed in the paper (§3).
- The strategy parameters behind each column.
