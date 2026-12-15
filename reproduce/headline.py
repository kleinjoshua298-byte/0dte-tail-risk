"""Recompute the paper's headline statistics from results/ alone and check them against reproduce/expected.json.

Inputs (results/):
  sessions.csv                          date, period (train / holdout / forward)
  pools/<pool>.history.csv.gz           daily P&L per candidate, day rules applied
  pools/<pool>.forward.csv.gz           same columns, forward sessions
  pools/naked_NQ.capital.csv            capital per NQ candidate (unit = PBO / DSR basis)
  books/book_index.csv                  named book -> pool column
  books/nq_named_return_on_margin.csv   daily return on sized margin, history + forward
  books/qqq_s_ten_policies.csv.gz       QQQ-S01..S10 daily P&L by assignment policy
Run: python reproduce/headline.py [--draws 2000] [--seed 7]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zdte import data, metrics, stats  # noqa: E402


def top10_table(pools, per):
    rows = []
    for name in pools:
        H = data.pool(name)
        tr = (per.reindex(H.index) == "train").to_numpy()
        X = H.to_numpy()
        s_tr, s_ho, s_all = stats.sharpe(X[tr]), stats.sharpe(X[~tr]), stats.sharpe(X)
        top = np.argsort(-np.nan_to_num(s_tr, nan=-np.inf))[:10]
        row = dict(pool=name, candidates=X.shape[1], top10_train=np.median(s_tr[top]), top10_holdout=np.median(s_ho[top]),
                   top10_all=np.median(s_all[top]))
        F = data.pool(name, "forward")
        if F is not None:
            f = F[H.columns[top]].to_numpy()
            row.update(forward_sessions=len(F), top10_fwd_sharpe=np.median(stats.sharpe(f)), top10_fwd_positive=int((f.sum(0) > 0).sum()),
                       top10_fwd_usd=np.median(f.mean(0)), top10_all_usd=np.median(X[:, top].mean(0)),
                       top10_holdout_usd=np.median(X[~tr][:, top].mean(0)))
        rows.append(row)
    return pd.DataFrame(rows)


def nq_pool_tests(per, draws, seed):
    H = data.pool("naked_NQ")
    R = (H / data.capital("unit").reindex(H.columns)).to_numpy()
    tr = (per.reindex(H.index) == "train").to_numpy()
    Xt = R[tr]
    s = np.sort(stats.sharpe(Xt))[::-1]
    null = stats.null_best_sharpe(Xt, draws, seed)
    p95 = np.quantile(null, 0.95)
    dsr = pd.Series(stats.dsr(Xt), index=H.columns)
    named = data.named_columns("naked_NQ")
    nd = pd.Series(dsr.reindex(named.to_numpy()).to_numpy(), index=named.index)
    out = dict(best_train_sharpe=s[0], tenth_train_sharpe=s[9], null_best_median=np.median(null), null_best_p95=p95,
               above_null_p95=int((s > p95).sum()), named_dsr_at_least_095=int((nd >= 0.95).sum()), named_books=len(nd))
    for lab, X in (("whole", R), ("train", Xt)):
        for metric in ("sharpe", "mean"):
            out[f"pbo_{lab}_{metric}"] = stats.pbo(X, metric)
    return out, nd.sort_index()


def named_nq_forward(per):
    R = data.nq_named_returns()
    g = R[(per.reindex(R.index) == "forward").to_numpy()].sum()
    return dict(forward_sessions=int((per.reindex(R.index) == "forward").sum()), books_positive=int((g > 0).sum()), books=len(g),
                median_forward_gain_pct=100 * g.median())


def qqq_s_median():
    S = data.qqq_s_books("hedge")
    hist = (data.periods().reindex(S.index) != "forward").to_numpy()
    T = pd.DataFrame({c: metrics.table_metrics(S[c].to_numpy()[hist]) for c in S}).T
    return T[["sharpe", "starr", "kappa3", "kappa4", "tail", "gpr", "omega", "burke", "martin", "mar", "r2"]].median().to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    per = data.periods()
    pd.set_option("display.width", 200)
    T = top10_table(list(data.pool_index().pool), per)
    print("Top 10 by training Sharpe, medians (annualized)\n", T.round(2).to_string(index=False), "\n")
    nq, nd = nq_pool_tests(per, a.draws, a.seed)
    print("NQ naked pool, training period\n", json.dumps({k: round(float(v), 3) for k, v in nq.items()}, indent=1), "\n")
    print("Named NQ books, DSR at N = 450 (training)\n", nd.round(3).to_string(), "\n")
    fw = named_nq_forward(per)
    print("Named NQ books, forward\n", json.dumps({k: round(float(v), 3) for k, v in fw.items()}, indent=1), "\n")
    qs = qqq_s_median()
    print("QQQ-S01..S10, hedge policy, median of the 10\n", json.dumps({k: round(float(v), 2) for k, v in qs.items()}, indent=1), "\n")
    E = json.loads(Path(__file__).with_name("expected.json").read_text())
    got = {f"{r.pool}.{k}": r[k] for _, r in T.iterrows() for k in T.columns if k != "pool" and pd.notna(r[k])}
    got.update({f"naked_NQ.{k}": v for k, v in nq.items()})
    got.update({f"named_NQ.{k}": v for k, v in fw.items()})
    got.update({f"qqq_s_hedge.{k}": v for k, v in qs.items()})
    rows = [dict(statistic=k, paper=v["value"], reproduced=round(float(got[k]), 3), tolerance=v["tol"],
                 ok=abs(float(got[k]) - v["value"]) <= v["tol"]) for k, v in E.items() if k in got]
    C = pd.DataFrame(rows)
    print("Against the paper\n", C.to_string(index=False))
    missing = [k for k in E if k not in got]
    if missing:
        print("\nNot computed:", ", ".join(missing))
    print(f"\n{int(C.ok.sum())} / {len(E)} within tolerance")
    sys.exit(0 if C.ok.all() and not missing else 1)


if __name__ == "__main__":
    main()
