"""Figure 7. NQ: every strategy meeting both training floors, not just the top ten. Rows = minimum train-only risk score, columns =
minimum training Sharpe; text = median annual return on sized margin of all strategies in the tile, colour = their median maximum
drawdown. Left: training; right: the same strategies in the holdout.
Reads results/pools/naked_NQ.{history.csv.gz, capital.csv, risk_score.csv}."""
from common import (SCORE_GATES, SHARPE_GATES, colourbar, grid_frame, nq_table, plt, save, shared_norm, tile_grid, tile_panel)

if __name__ == "__main__":
    F = nq_table()
    g = tile_grid(F, "sharpe_tr", SHARPE_GATES, "score", SCORE_GATES, "ann_tr", ["ann_tr", "ann_ho", "mdd_tr", "mdd_ho"], top=None)
    norm = shared_norm([g["mdd_tr"], g["mdd_ho"]], lo0=False)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
    for ax, per, head in ((axes[0], "tr", "TRAIN (to 2025-06-30)"), (axes[1], "ho", "HOLDOUT (2025-07 to 2026-09-18): same strategies")):
        def text(i, j, per=per):
            v = g[f"ann_{per}"][i, j]
            return None if v != v else [(f"{v * 100:.1f}%", 7.5, True), (f"n={g['n'][i, j]}", 5.5, False)]
        tile_panel(ax, g[f"mdd_{per}"] * 100, norm, "viridis", SHARPE_GATES, SCORE_GATES, "minimum train Sharpe",
                   "minimum train-only risk score", head, text)
    colourbar(fig, axes, "viridis", norm, "median max drawdown, % of sized margin")
    save(fig, "fig07_all_strategies", grid_frame(g, SHARPE_GATES, SCORE_GATES, "all"))
