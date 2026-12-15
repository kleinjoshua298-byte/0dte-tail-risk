"""Shared pieces for the figure scripts: style, the NQ per-strategy table, tile grids and the tile heatmap."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zdte import data, metrics, stats  # noqa: E402

OUT = ROOT / "figures" / "out"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID, EMPTY = "#1f2328", "#59636e", "#e6e6e6", "#eef0f2"
SPLIT = data.SPLIT
SCORE_GATES = list(range(0, 100, 10))
STARR_GATES_TRAIN = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5]
STARR_GATES_HOLDOUT = [0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0]
SHARPE_GATES = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]
GROUP_COLOURS = {"desk": "#d62728", "sharpe_table": "#1f77b4", "return_weighted": "#2ca02c"}
GROUP_NAMES = {"desk": "Desk pick", "sharpe_table": "§9 Sharpe", "return_weighted": "§11 return-wtd"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#9aa0a6", "axes.linewidth": 0.7,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9,
                     "savefig.dpi": 200, "savefig.facecolor": "white", "savefig.bbox": "tight"})


def money(v, _=None):
    a, s = abs(v), "−" if v < 0 else ""
    return f"{s}${a / 1e6:.1f}M" if a >= 1e6 else f"{s}${a / 1e3:.0f}k" if a >= 1e3 else f"{s}${a:.0f}"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def nice(v):
    """Round to two significant figures."""
    if v == 0 or not np.isfinite(v):
        return 0.0
    m = 10 ** (np.floor(np.log10(abs(v))) - 1)
    return float(np.round(v / m) * m)


def quantile_gates(x):
    """Floors at the 0th, 10th, ..., 90th percentile of x, rounded, duplicates dropped."""
    out = []
    for q in np.arange(0, 1.0, 0.1):
        v = nice(float(np.quantile(x, q)))
        if v not in out:
            out.append(v)
    return out


def nq_table(forward=False):
    """One row per NQ candidate: train / holdout (and forward) metrics on sized margin, train-only risk score, simulated DSR."""
    H = data.pool("naked_NQ")
    cap = data.capital("sized").reindex(H.columns)
    per = data.periods().reindex(H.index)
    R = H / cap
    tr = (per == "train").to_numpy()
    parts = {"tr": R[tr], "ho": R[~tr]}
    if forward:
        parts["fw"] = data.pool("naked_NQ", "forward")[H.columns] / cap
    rows = {c: {f"{k}_{t}": v for t, X in parts.items() for k, v in metrics.pool_metrics(X[c].to_numpy()).items()} for c in H.columns}
    F = pd.DataFrame.from_dict(rows, orient="index")
    F["score"] = data.risk_scores("naked_NQ").risk_score_train.reindex(F.index)
    F["dsrsim_tr"], _ = stats.simulated_dsr(parts["tr"].to_numpy())
    if forward:
        F["dsrsim_ho"], mx = stats.simulated_dsr(parts["ho"].to_numpy())
        fw = parts["fw"]
        F["mpos_fw"] = [metrics.months_positive(fw[c].to_numpy(), complete_only=True) for c in F.index]
        F["tot_fw"] = fw.sum().reindex(F.index)
        F.attrs.update(forward_sessions=len(fw), forward_first=fw.index[0], forward_last=fw.index[-1])
    return F


def tile_grid(F, xcol, xs, ycol, ys, rank, keys, top=10):
    """Tile (i, j): rows of F with ycol >= ys[i] and xcol >= xs[j]; the `top` with the highest `rank` (all if top is None);
    medians of `keys`. Returns {key: array}, plus 'n' (strategies passing both gates)."""
    g = {k: np.full((len(ys), len(xs)), np.nan) for k in keys}
    g["n"] = np.zeros((len(ys), len(xs)), int)
    for i, yv in enumerate(ys):
        for j, xv in enumerate(xs):
            G = F[(F[xcol] >= xv) & (F[ycol] >= yv)]
            g["n"][i, j] = len(G)
            if len(G):
                T = G.nlargest(top, rank) if top else G
                for k in keys:
                    g[k][i, j] = T[k].median()
    return g


def grid_frame(g, xs, ys, label):
    """Long table of a tile grid, for the CSV written next to each figure."""
    rows = []
    for i, yv in enumerate(ys):
        for j, xv in enumerate(xs):
            rows.append(dict(panel=label, row_gate=yv, col_gate=xv, **{k: v[i, j] for k, v in g.items()}))
    return pd.DataFrame(rows)


def tile_panel(ax, colour, norm, cmap, xs, ys, xlab, ylab, title, text, first_all=False):
    """Heatmap of `colour` (2-D array) with per-tile text lines. text(i, j) -> list of (string, fontsize, bold)."""
    cm = matplotlib.colormaps[cmap].copy()
    cm.set_bad(EMPTY)
    ax.imshow(np.ma.masked_invalid(colour), cmap=cm, norm=norm, aspect="auto")
    fmt = lambda v, k: "all" if first_all and k == 0 and v > 0 else f"≥{v:g}"
    ax.set_xticks(range(len(xs)), [fmt(v, k) for k, v in enumerate(xs)])
    ax.set_yticks(range(len(ys)), [fmt(v, k) for k, v in enumerate(ys)])
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left", fontweight="bold", color=INK)
    ax.set_xticks(np.arange(-.5, len(xs)), minor=True)
    ax.set_yticks(np.arange(-.5, len(ys)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(labelsize=6.5)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(ys)):
        for j in range(len(xs)):
            lines = text(i, j)
            if not lines:
                ax.text(j, i, "–", ha="center", va="center", color=MUTED, fontsize=7)
                continue
            rgb = cm(norm(colour[i, j]))[:3]
            tc = "white" if 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.5 else INK
            offs = np.linspace(-0.22, 0.22, len(lines)) if len(lines) > 1 else [0]
            for (s, size, bold), dy in zip(lines, offs):
                ax.text(j, i + dy, s, ha="center", va="center", fontsize=size, color=tc, fontweight="bold" if bold else "normal")


def colourbar(fig, axes, cmap, norm, label, pct=True):
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, shrink=0.9, pad=0.01)
    if pct:
        cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    cb.set_label(label, fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    return cb


def shared_norm(arrays, scale=100, lo0=True):
    """One colour scale over several tile arrays (e.g. the left and right panel)."""
    v = np.concatenate([np.ravel(a) for a in arrays]) * scale
    return Normalize(0 if lo0 else np.nanmin(v), np.nanmax(v))


CAT10 = ["#2f6fd6", "#e8643a", "#1aa37a", "#8e5cc4", "#d4a017", "#d6457f", "#3aa6c4", "#7a8a2e", "#a0603a", "#5b6abf"]


def rolling_figure(P, name, window=252):
    """P: DataFrame of daily P&L (sessions x books). Left: P&L over the next `window` sessions by start date; right: the worst
    drawdown inside that window. Faded line per book, median in black, dotted line at the end of training."""
    X = P.to_numpy(float)
    n = len(X) - window + 1
    net = np.empty((n, X.shape[1]))
    worst = np.empty((n, X.shape[1]))
    for s in range(n):
        c = np.cumsum(X[s:s + window], 0)
        net[s] = c[-1]
        worst[s] = (c - np.maximum.accumulate(np.vstack([np.zeros(X.shape[1]), c]), 0)[1:]).min(0)
    x = P.index[:n]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 2.3))
    for ax, Y, title in ((axes[0], net, "12-month P&L by start date"), (axes[1], worst, "Worst drawdown within those 12 months")):
        for k, c in enumerate(CAT10[:X.shape[1]]):
            ax.plot(x, Y[:, k], color=c, lw=0.8, alpha=0.5)
        ax.plot(x, np.median(Y, 1), color="#222222", lw=1.8)
        ax.axvline(SPLIT, color="#444444", lw=0.8, ls=":")
        ax.text(SPLIT, 1.0, " HOLDOUT →", transform=ax.get_xaxis_transform(), fontsize=6.5, color=MUTED, va="top")
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(money))
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left")
        clean(ax)
    axes[1].axhline(0, color="#999999", lw=0.6)
    hs = [plt.Line2D([], [], color=c, lw=1.4) for c in CAT10[:X.shape[1]]] + [plt.Line2D([], [], color="#222222", lw=1.8)]
    fig.legend(hs, list(P.columns) + [f"Median of the {X.shape[1]}"], loc="lower center", ncol=11, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    msg = f"{name}: median 12-month P&L {money(np.median(np.median(net, 0)))}, median worst-window drawdown {money(np.median(worst.min(0)))}"
    print(msg.replace("−", "-"))
    save(fig, name)


def save(fig, name, tiles=None):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    if tiles is not None:
        tiles.to_csv(OUT / f"{name}_tiles.csv", index=False, float_format="%.6g", lineterminator="\n")
    print("wrote", OUT / f"{name}.png")
