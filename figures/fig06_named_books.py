"""Figure 6. The thirteen named NQ books at their own training values on the axes of Figure 5; grey = all 450 candidates, thin
lines = Figure 5's gates, colour = how the paper selected the book (books/book_index.csv, selected_by).
Reads the same files as Figure 5 plus results/books/book_index.csv."""
from common import (GROUP_COLOURS, GROUP_NAMES, SCORE_GATES, STARR_GATES_TRAIN, clean, data, nq_table, plt, quantile_gates,
                    save)


def gates(ax, xs=(), ys=()):
    for v in xs:
        ax.axvline(v, color="#c7cbd1", lw=.6, zorder=0)
    for v in ys:
        ax.axhline(v, color="#c7cbd1", lw=.6, zorder=0)


def labels(ax, pts, min_dy):
    """pts: (x, y, text, colour). Labels to the right of each point, nudged apart vertically."""
    pts = sorted(pts, key=lambda p: p[1])
    ys = []
    for _, y, _, _ in pts:
        ys.append(max(y, ys[-1] + min_dy) if ys else y)
    top = ax.get_ylim()[1] - min_dy * .6
    for k in range(len(ys) - 1, -1, -1):
        ys[k] = min(ys[k], top if k == len(ys) - 1 else ys[k + 1] - min_dy)
    for (x, y, t, c), ly in zip(pts, ys):
        ax.annotate(t, (x, y), xytext=(x, ly), fontsize=6.5, fontweight="bold", color="white", va="center",
                    bbox=dict(boxstyle="round,pad=.2", fc=c, ec="none"), arrowprops=dict(arrowstyle="-", color=c, lw=.7, shrinkA=0, shrinkB=2))


if __name__ == "__main__":
    F = nq_table()
    B = data.books()
    B = B[B.pool == "naked_NQ"].set_index("column")
    P = F.loc[B.index]
    col = B.selected_by.map(GROUP_COLOURS)
    short = B.book.str.replace("NQ-", "")
    fig, ((a, z), (b, st)) = plt.subplots(2, 2, figsize=(7.0, 6.4), constrained_layout=True)
    for ax in (a, z):
        ax.scatter(F.starr_tr, F.score, s=4, color="#d1d5db", lw=0, zorder=1)
        gates(ax, STARR_GATES_TRAIN, SCORE_GATES)
        ax.scatter(P.starr_tr, P.score, s=16, c=col, ec="white", lw=.5, zorder=3)
        ax.set_xlabel("train STARR")
        ax.set_ylabel("train-only risk score")
    x0, x1, y0, y1 = P.starr_tr.min() - .15, P.starr_tr.max() + .6, P.score.min() - 2, P.score.max() + 2
    a.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#0b5394", lw=.9, ls="--", zorder=4))
    a.set_title("(a) axes · all 450 books", loc="left", fontweight="bold")
    z.set_xlim(x0, x1)
    z.set_ylim(y0, y1)
    z.set_title("(a) zoom on the named books", loc="left", fontweight="bold")
    labels(z, [(P.at[c, "starr_tr"] + .04, P.at[c, "score"], short[c], col[c]) for c in P.index], (y1 - y0) * .08)
    b.scatter(F.dsrsim_tr, F.r2_tr, s=4, color="#d1d5db", lw=0, zorder=1)
    gates(b, quantile_gates(F.dsrsim_tr), quantile_gates(F.r2_tr))
    b.scatter(P.dsrsim_tr, P.r2_tr, s=16, c=col, ec="white", lw=.5, zorder=3)
    b.set_xlabel("train simulated DSR")
    b.set_ylabel("train R²")
    b.set_title("(b) axes · all 450 books", loc="left", fontweight="bold")
    gates(st, ys=quantile_gates(F.r2_tr))
    order = {g: k for k, g in enumerate(GROUP_NAMES)}
    for c in P.index:
        st.scatter([order[B.at[c, "selected_by"]]], [P.at[c, "r2_tr"]], s=16, color=col[c], ec="white", lw=.5, zorder=3)
    st.set_xticks(list(order.values()), list(GROUP_NAMES.values()))
    st.set_xlim(-.4, 2.9)
    st.set_ylim(P.r2_tr.min() - .02, P.r2_tr.max() + .03)
    st.set_ylabel("train R²")
    span = st.get_ylim()[1] - st.get_ylim()[0]
    for g, k in order.items():
        ids = [c for c in P.index if B.at[c, "selected_by"] == g]
        labels(st, [(k + .08, P.at[c, "r2_tr"], short[c], col[c]) for c in ids], span * .075)
    lo, hi = f"{P.dsrsim_tr.min():.2f}", f"{P.dsrsim_tr.max():.2f}"
    st.set_title(f"(b) by R² (all 13: simulated DSR = {lo})" if lo == hi else f"(b) by R² (simulated DSR {lo}–{hi})", loc="left", fontweight="bold")
    for ax in (a, z, b, st):
        clean(ax)
    save(fig, "fig06_named_books")
