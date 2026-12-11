# config

| File | Holds |
|---|---|
| `rules.example.yaml` | Day-rule minutes, windows, thresholds and weights read by `zdte.day_rules`. Placeholder values. |
| `books.example.yaml` | Book schema: root, sides, entry windows, delta, stop multiple, wing, rules on/off. Placeholder values. |
| `stress.example.yaml` | Stress-test windows (entry minutes are placeholders), stop distances, eras, shock periods, data paths per ticker. |
| `fomc_dates.csv` | FOMC statement dates (public Federal Reserve calendar), one `date` column. |
| `paths.example.yaml` | Where your market data lives (`DATA_ROOT`) and where outputs go (`OUT_ROOT`). |

Copy each `*.example.yaml` to the same name without `.example` and fill it in. The unsuffixed copies are ignored by git.

The paper's series were built with an FOMC list that omits 2026-10-28, so in `results/pools/naked_NQ.forward.csv.gz` that session trades every window. `fomc_dates.csv` has the full calendar; drop that date to reproduce the published forward.
