# zdte engine

These are the simulation functions behind the paper's backtests. They need market data, which this release does not include. Strategy parameters are left to the caller, because the paper withholds them: target deltas, entry minutes, entry windows, stop multiples and wing sizes. None of these has a default. The functions were checked against the paper's private backtester on recorded sessions and give the same P&L to within 1e-9.

## Data to connect

| Input | Shape | Used by |
|---|---|---|
| One-minute option quotes for one session and expiry | table: `timestamp` (tz-aware) or `m` (minute after 09:30 ET), `strike`, `call` or `right`, `bid`, `ask`; `bsz` / `asz` (displayed sizes) for the liquidity model. Parquet or CSV, one file per session | `quotes.chain_from_quotes`, `quotes.chain_matrices`, `quotes.fresh_masks` |
| Option trade tape with the prevailing quote at each print | table: `ts`, `strike`, `right`, `bid`, `ask`, `quote_state` | `quotes.clean_tape`, `legs.tape_stops` |
| Per-session rule inputs | `entries`: `date`, `m`, `S`, `straddle` (ATM call + put mid), `ret_sofar` (log return since 09:30), rows at the configured minutes; `days`: `date`, `rv_day` (sqrt of the summed squared one-minute log returns). Parquet or CSV | `day_rules.rule_inputs` |
| Futures trade prints for the hedge instrument | table: `timestamp`, `price`, `size`, one session | `hedge.FuturesTape` |

Each session has 390 minutes, from 09:30 to 15:59 New York time. Time to expiry is (minutes left) / (390 × 252) years.

## Modules

- `pricing`: Black-Scholes with r = 0, bisection implied vol, and the put-call-parity spot (single minute or whole path).
- `quotes`: chains `{(strike, is_call): rows}` with row 0 bid, row 1 ask and rows 2-3 displayed sizes, forward-filled. Also the matrix form, sane, tradeable, fresh and stale masks, and the cleaned tape.
- `legs`: strike picks by |delta|, quote and tape stops and their combination, exit P&L for a naked short (cash-settled, or physically settled with an assignment close), credit spreads, wing pickers (points, % of spot, delta, price cap) and the marked intraday curve.
- `margin`: Reg-T and SPAN-style naked requirements, spread requirement, and sized capital (the 95th percentile of the daily peak).
- `liquidity`: exchange conventions per root (tick, sane floor, fee, point value); the depth walk; the depleting shared book; `simulate_book` (now / TWAP / patient); `simulate_stream` (stress layers: crisis exits, surface shading; mitigations: stop ladder, strike split); `simulate_jitter`; stop schedules with delayed fills.
- `day_rules`: the size, tilt and FOMC day rules as daily multipliers per (side, window), parameters from a config; `book_pnl` combines unit leg P&L into a book. The paper's skip rule is not included. Checked against the private rule code on every root's full history: identical multipliers.
- `hedge`: futures tape VWAP fills, the futures-implied underlying, sticky-strike greeks on stale quotes, hedge weights (full delta, exponential in the loss share, liquidity circuit-breakers), contract sizing, hedge P&L, and the trailing minimum-variance beta.
