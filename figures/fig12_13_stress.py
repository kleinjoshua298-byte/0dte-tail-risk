"""Figures 12 and 13 (historical stress test). Called by reproduce/stress_test.py, which builds the per-session tables from public data.
Figure 13, left column, reads results/stress/backtest_daily.csv: date, <TICKER>_pnl (median daily P&L of the ten books, day rules on; 0 on
skip days) and <TICKER>_oc (open-to-close move)."""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

from zdte.stress import moment_stats, outcome_table  # noqa: E402

BASE, STRAT, SHOCK = "#9a9a9a", "#1f5fd1", "#d4402a"
A0 = 0.02
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.8,
                     "xtick.color": "#555555", "ytick.color": "#555555", "axes.labelcolor": "#444444"})


def _periods(s, tk):
    eras = [(e[0], e[1], e[2] + "-12-31") for e in s["eras"] if tk == "SPY" or int(e[1]) >= 2011]
    if tk == "SPY":
        eras.insert(1, ("2008 Q4", *s["q4_2008"]))
    return eras


def heat(ax, tk, D, s, k, W, L):
    T = outcome_table(D, s["calibration_window"], k, _periods(s, tk), W, L)
    M = T[["none", "one", "both", "legs", "usd"]].to_numpy()
    bad = np.column_stack([(1 - M[:, 0]) / 0.30, M[:, 1] / 0.30, M[:, 2] / 0.30, M[:, 3] / 0.30, (2 * W - M[:, 4]) / (2 * W)])
    shade = np.clip(bad, 0, 1)
    ax.imshow(shade, cmap="Oranges", vmin=-0.05, vmax=1.1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.0f}" if j == 4 else f"{M[i, j]:.1%}", ha="center", va="center", fontsize=7.5,
                    color="white" if shade[i, j] > 0.7 else "#222222")
    ax.set_xticks(range(5), ["0 legs\nstopped", "1 leg\nstopped", "2 legs\nstopped", "legs\nstopped", "E[$/day]"], fontsize=7.5)
    ax.set_yticks(range(len(T)), [f"{p}  ({n})" for p, n in zip(T.period, T.sessions)], fontsize=7.5); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"{tk}: days by outcome, stop at {k:.2f} implied sigma", loc="left", fontsize=9, color="#333333")


def fig12(days, kc, s, W, L, p, path):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.4), dpi=220, gridspec_kw=dict(wspace=0.22))
    for ax, tk in zip(axes, ("QQQ", "SPY")):
        heat(ax, tk, days[tk], s, kc[tk], W, L)
    fig.text(0.5, -0.06, f"{s['calibration_window']} entry; stop distance set so each ticker's {s['base_era']} days stop {p:.1%} of legs; priced with "
             f"the median legs of the ten books (surviving ${W:.0f}, stopped ${L:.0f}). Shading absolute: stop shares 0-30%, E[$/day] +{2 * W:.0f} -> 0.",
             ha="center", fontsize=6.5, color="#555555")
    fig.savefig(path, facecolor="white", bbox_inches="tight"); plt.close(fig)


def _share(x, bins):
    h, e = np.histogram(np.clip(x, bins[0], bins[-1]), bins=bins)
    return h / max(len(x), 1), e


def _draw(ax, base, comp, bins, labels, title, xlabel):
    hb, e = _share(base, bins); hc, _ = _share(comp, bins)
    ax.stairs(hb, e, color=BASE, fill=True, alpha=0.55, label=labels[0], zorder=2)
    ax.stairs(hc, e, color=labels[2], lw=1.7, label=labels[1], zorder=4)
    ax.set_yscale("function", functions=(lambda y: np.log1p(np.maximum(y, 0) / A0), lambda v: A0 * np.expm1(v)))
    top = max(hb.max(), hc.max())
    ax.set_ylim(0, top * 1.08)
    ax.yaxis.set_major_locator(FixedLocator(np.arange(0, top + 0.1, 0.1))); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_minor_locator(FixedLocator([0.01, 0.02, 0.05])); ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.tick_params(axis="y", which="minor", labelsize=6.5, colors="#888888")
    ax.grid(axis="y", which="major", color="#dddddd", lw=0.7); ax.grid(axis="y", which="minor", color="#f0f0f0", lw=0.5); ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=8.5, color="#333333", pad=30); ax.set_xlabel(xlabel, fontsize=7.5); ax.set_ylabel("share of days", fontsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    lg = ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=6.5, borderaxespad=0.2, handlelength=1.4)
    for t, c in zip(lg.get_texts(), ("#555555", labels[2])):
        t.set_color(c)


def fig13(days, backtest_csv, s, w, path):
    Bt = pd.read_csv(backtest_csv, parse_dates=["date"])
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.8), dpi=220, gridspec_kw=dict(hspace=0.75, wspace=0.22))
    notes = []
    for row, tk in enumerate(("QQQ", "SPY")):
        D = days[tk]
        m, st = Bt[f"{tk}_oc"], Bt[f"{tk}_pnl"]
        ok = (m.notna() & st.notna() & (st != 0)).to_numpy(); mm, ss = m[ok].to_numpy(), st[ok].to_numpy()
        zm, zs = (mm - mm.mean()) / mm.std(), (ss - ss.mean()) / ss.std()
        a1, a2 = moment_stats(mm), moment_stats(ss)
        _draw(axes[row, 0], zm, zs, np.linspace(-6, 6, 49),
              (f"{tk} open-to-close: skew {a1['skew']:+.2f}, ex. kurt {a1['kurt']:.1f}, < -2 sd {(zm < -2).mean():.1%}, > +2 sd {(zm > 2).mean():.1%}",
               f"Top-10 median P&L: skew {a2['skew']:+.2f}, ex. kurt {a2['kurt']:.1f}, < -2 sd {(zs < -2).mean():.1%}, > +2 sd {(zs > 2).mean():.1%}",
               STRAT), f"{tk}: backtest, {ok.sum()} traded sessions", "Standard deviations from the mean (each series by its own)")
        a = D[f"{w}_z"].to_numpy(); bw = D[D.date >= s["backtest_start"]]; b = bw[f"{w}_z"].to_numpy()
        span = f"{D.date.min().year}-{str(D.date.max().year)[2:]}"
        _draw(axes[row, 1], a, b, np.linspace(-5, 5, 41),
              (f"All {span} ({len(a)} d, IV {D.iv.median():.0%}): |move| > 1 {(np.abs(a) > 1).mean():.1%}, > 2 {(np.abs(a) > 2).mean():.1%}",
               f"Backtest window ({len(b)} d, IV {bw.iv.median():.0%}): |move| > 1 {(np.abs(b) > 1).mean():.1%}, > 2 {(np.abs(b) > 2).mean():.1%}",
               STRAT), f"{tk}: {w} -> close move in implied sigma", "Afternoon move / implied move")
        mask = np.zeros(len(D), bool); counts = []
        for lab, s0, s1 in s["shocks"]:
            x = ((D.date >= s0) & (D.date <= s1)).to_numpy()
            if x.any():
                counts.append(f"{lab} {x.sum()}"); mask |= x
        c = a[mask]
        _draw(axes[row, 2], a, c, np.linspace(-5, 5, 41),
              (f"All days ({len(a)} d, IV {D.iv.median():.0%}): |move| > 1 {(np.abs(a) > 1).mean():.1%}, > 2 {(np.abs(a) > 2).mean():.1%}",
               f"Shock days ({len(c)} d, IV {D[mask].iv.median():.0%}): |move| > 1 {(np.abs(c) > 1).mean():.1%}, > 2 {(np.abs(c) > 2).mean():.1%}",
               SHOCK), f"{tk}: bear markets / volatility shocks (pooled)", "Afternoon move / implied move")
        notes.append(f"{tk} skip days {int((st == 0).sum())}; shock days: " + ", ".join(counts))
    fig.text(0.5, 0.01, "Column 1 drops day-rule skip days (P&L exactly 0). Columns 2-3: prior-close IV from the free EOD archive. "
             "Y axis: share of days per bin, compressed log scale.\n" + ".  ".join(notes) + ".", ha="center", va="top", fontsize=6.5, color="#555555")
    fig.savefig(path, facecolor="white", bbox_inches="tight"); plt.close(fig)
