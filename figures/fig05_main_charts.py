"""Figure 5. NQ: the top ten books by training return on sized margin under two pairs of training filters; left = training, right =
the same ten books in the holdout, not re-ranked.
  (a) train-only risk score (rows) x train STARR (columns): text = median annual return, small line = median max drawdown,
      colour = median ES 5%.
  (b) simulated DSR (columns) x train equity-line R² (rows), gates at the pool's 0-90th percentiles: text = median annual return,
      small line = median Sharpe, colour = median share of 21-session months positive.
Reads results/pools/naked_NQ.{history.csv.gz, capital.csv, risk_score.csv}. Also writes fig05_main_charts_tiles.csv."""
import pandas as pd

from common import (SCORE_GATES, STARR_GATES_TRAIN, colourbar, grid_frame, nq_table, plt, quantile_gates, save, shared_norm,
                    tile_grid, tile_panel)


def pct(v):
    return f"{v * 100:.0f}%" if abs(v) >= 1 else f"{v * 100:.1f}%"


def main_charts(F, a, b, pick, show, heads, name, months_from_zero=False):
    """a, b: (xcol, xs, xlab, ycol, ys, ylab, first_all). pick / show: period tags; heads: panel titles."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), constrained_layout=True)
    frames = []
    for row, (spec, colour, sub, cmap, clab, lo0) in enumerate((
            (a, "es5", "mdd", "Reds", "median ES 5% of the ten books, % of sized margin per day", True),
            (b, "mpos", "sharpe", "viridis", "median share of 21-session months positive", months_from_zero))):
        xcol, xs, xlab, ycol, ys, ylab, first_all = spec
        keys = [f"{k}_{p}" for k in ("ann", colour, sub) for p in (pick, show)] + (["tot_fw"] if show == "fw" else [])
        g = tile_grid(F, xcol, xs, ycol, ys, f"ann_{pick}", keys)
        norm = shared_norm([g[f"{colour}_{pick}"], g[f"{colour}_{show}"]], lo0=lo0)
        for col, per in enumerate((pick, show)):
            def text(i, j, per=per):
                ret = g[f"ann_{per}"][i, j]
                if ret != ret:
                    return None
                s = g[f"{sub}_{per}"][i, j]
                lines = [(pct(ret), 8, True), (f"DD {s * 100:.1f}%" if sub == "mdd" else f"Sh {s:.2f}", 5.5, False)]
                if per == "fw":
                    lines.insert(0, (f"{F.attrs['forward_sessions']}d {g['tot_fw'][i, j] * 100:+.1f}%", 5.5, False))
                return lines
            tile_panel(axes[row, col], g[f"{colour}_{per}"] * 100, norm, cmap, xs, ys, xlab, ylab,
                       f"({'ab'[row]}) {heads[col]}", text, first_all)
        frames.append(grid_frame(g, xs, ys, "ab"[row]))
        colourbar(fig, axes[row, :], cmap, norm, clab)
    save(fig, name, pd.concat(frames))


if __name__ == "__main__":
    F = nq_table()
    a = ("starr_tr", STARR_GATES_TRAIN, "minimum train STARR", "score", SCORE_GATES, "minimum train-only risk score", False)
    b = ("dsrsim_tr", quantile_gates(F.dsrsim_tr), "minimum simulated DSR", "r2_tr", quantile_gates(F.r2_tr), "minimum train R²", True)
    main_charts(F, a, b, "tr", "ho", ("TRAIN (to 2025-06-30): ranking period", "HOLDOUT (2025-07 to 2026-09-18): same ten books"),
                "fig05_main_charts")
