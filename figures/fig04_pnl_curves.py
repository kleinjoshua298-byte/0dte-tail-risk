"""Figure 4. Hand-picked strategies' cumulative P&L against the median and mean of the top 10 / 50 / 200 naked strategies by risk
score (risk_rank: score descending, ties in the paper's order), with drawdown strips.
Reads results/pools/naked_{NQ,QQQ,NDX,SPY}.history.csv.gz, <pool>.risk_score.csv, books/book_index.csv."""
import numpy as np
import pandas as pd

from common import GRID, INK, MUTED, SPLIT, clean, data, matplotlib, plt, save

PANELS = [("naked_NQ", "NQ (per NDX-equivalent)"), ("naked_QQQ", "QQQ"), ("naked_NDX", "NDX"), ("naked_SPY", "SPY")]
GREYS = {10: "#55534f", 50: "#8d8b86", 200: "#bdbbb6"}
PICK_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]


def dd(c):
    return c - np.maximum.accumulate(np.r_[0.0, c])[1:]


def thousands(v, _=None):
    s = "−" if v < 0 else ""
    return f"{s}${abs(v) / 1e3:,.0f}k" if abs(v) >= 1e3 else f"{s}${abs(v):,.0f}"


if __name__ == "__main__":
    B = data.books()
    fig = plt.figure(figsize=(9.4, 6.3), constrained_layout=True)
    gs = fig.add_gridspec(4, 2, height_ratios=[3, 1.05, 3, 1.05])
    for k, (pool, title) in enumerate(PANELS):
        r, c = divmod(k, 2)
        ax = fig.add_subplot(gs[2 * r, c])
        axd = fig.add_subplot(gs[2 * r + 1, c], sharex=ax)
        H = data.pool(pool)
        H = H[(data.periods().reindex(H.index) != "forward").to_numpy()]
        ranked = data.risk_scores(pool).risk_rank.sort_values().index
        dates = H.index
        for n in (200, 50, 10):
            C = H[ranked[:n]].cumsum().to_numpy()
            ax.plot(dates, np.median(C, 1), color=GREYS[n], lw=1.1, label=f"Top {n} by score: median")
            ax.plot(dates, C.mean(1), color=GREYS[n], lw=0.9, ls=(0, (4, 2)), label=f"Top {n} by score: mean")
        D10 = np.column_stack([dd(H[c].cumsum().to_numpy()) for c in ranked[:10]])
        axd.plot(dates, np.median(D10, 1), color=GREYS[10], lw=1.0)
        picks = B[(B.pool == pool) & (B.figure4 > 0)].sort_values("figure4")
        for col, (book, column) in zip(PICK_COLOURS, zip(picks.book, picks.column)):
            y = H[column].cumsum().to_numpy()
            ax.plot(dates, y, color=col, lw=1.6)
            ax.annotate(book, (dates[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK, va="center")
            axd.plot(dates, dd(y), color=col, lw=1.0)
        for a in (ax, axd):
            a.axvline(SPLIT, color=MUTED, lw=0.8, ls=":")
            a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(thousands))
            a.grid(color=GRID, lw=0.5)
            clean(a)
        ax.text(SPLIT, ax.get_ylim()[1], " HOLDOUT →", fontsize=7, color=MUTED, va="top")
        ax.set_title(title, loc="left")
        ax.set_ylabel("Cumulative P&L ($ per unit)", fontsize=7.5)
        axd.set_ylabel("Drawdown", fontsize=7.5)
        axd.set_ylim(top=0)
        plt.setp(ax.get_xticklabels(), visible=False)
        axd.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        axd.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        ax.set_xlim(dates[0], dates[-1] + pd.Timedelta(days=150))
    h, lab = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.045), fontsize=7, frameon=False)
    save(fig, "fig04_pnl_curves")
