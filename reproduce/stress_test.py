"""Paper §15 end to end from public data: prior-close IV, price-path stops, regime and era tables, calibrated stop distance,
era multiples applied to the ten QQQ books, Figures 12 and 13.

Inputs (see reproduce/DATA.md): config/paths.yaml (DATA_ROOT, OUT_ROOT), config/stress.yaml (copy of stress.example.yaml),
the free EOD option chains and one-minute bars under DATA_ROOT, and results/stress/ (book legs summary and the backtest series for
Figure 13, left).
Usage: python reproduce/stress_test.py [--config config/stress.yaml] [--paths config/paths.yaml]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "figures"))
from zdte import stress as ST  # noqa: E402
from zdte.day_rules import load_config  # noqa: E402

RES = os.path.join(ROOT, "results", "stress")


def build_days(tk, tcfg, cfg, data_root):
    bars = ST.rth_minutes(pd.read_parquet(os.path.join(data_root, tcfg["bars"])))
    chains = os.path.join(data_root, tcfg["chains"])
    iv = ST.prior_close_iv(ST.chain_files(chains), os.path.join(chains, "underlying_prices.parquet"), tcfg.get("front_proxy_through"))
    c = {"stress": dict(cfg["stress"])}
    if tk != "SPY":
        c["stress"]["eras"] = [e for e in cfg["stress"]["eras"] if int(e[1]) >= 2011]
    D, q = ST.simulate_days(bars, iv, c)
    return D, q, ST.summarize(D, c)


def regime_table(Dq, Dspy, w, k):
    rows = []
    for b in Dq.bucket.cat.categories:
        r = dict(bucket=b)
        for tk, D in (("QQQ", Dq), ("SPY", Dspy)):
            g = D[D.bucket == b]
            r.update({f"{tk}_days": len(g), f"{tk}_var_ratio": g[f"{w}_vr"].median(), f"{tk}_stops_per_leg": g[f"{w}_k{k}_stops"].sum() / (2 * len(g)),
                      f"{tk}_itm_128": (g[f"{w}_z"].abs() > 1.28).mean()})
        rows.append(r)
    return pd.DataFrame(rows)


def era_table(S, D, windows, k, q4):
    out = []
    for era in [e for e in S.era.unique() if e != "all"] + ["2008 Q4"]:
        if era == "2008 Q4":
            g = D[(D.date >= q4[0]) & (D.date <= q4[1])]
            if not len(g):
                continue
            r = dict(era=era, days=len(g), iv_med=g.iv.median(), var_ratio=g[f"{windows[0]}_vr"].median(), both=(g[f"{windows[0]}_k{k}_stops"] == 2).mean())
            for w in windows:
                r[f"stops_{w}"] = g[f"{w}_k{k}_stops"].sum() / (2 * len(g))
        else:
            s = S[(S.era == era) & (S.bucket == "all")].set_index("window")
            r = dict(era=era, days=int(s.n.iloc[0]), iv_med=s.iv_med.iloc[0], var_ratio=s.vr_med.loc[windows[0]], both=s[f"k{k}_both"].loc[windows[0]])
            for w in windows:
                r[f"stops_{w}"] = s[f"k{k}_stop_leg"].loc[w]
        out.append(r)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "stress.yaml"))
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.yaml"))
    a = ap.parse_args()
    cfg = load_config(a.config); paths = load_config(a.paths); s = cfg["stress"]
    here = lambda p: p if os.path.isabs(p) else os.path.join(ROOT, p)   # noqa: E731  relative paths are relative to the repository
    data_root = here(paths["DATA_ROOT"])
    out = os.path.join(here(paths.get("OUT_ROOT", "out")), "stress"); os.makedirs(out, exist_ok=True)
    days, summ = {}, {}
    for tk, tcfg in cfg["tickers"].items():
        D, q, S = build_days(tk, tcfg, cfg, data_root)
        days[tk], summ[tk] = D, S
        D.to_parquet(os.path.join(out, f"days_{tk}.parquet")); S.to_csv(os.path.join(out, f"summary_{tk}.csv"), index=False)
        print(f"{tk}: {len(D)} sessions, IV/RV cuts {np.round(q, 2)}")
    windows = list(s["windows"]); k = s["ks"][1]; w0 = s["calibration_window"]
    regime_table(days["QQQ"], days["SPY"], w0, k).to_csv(os.path.join(out, "table_regime.csv"), index=False)
    for tk in days:
        era_table(summ[tk], days[tk], windows, k, s["q4_2008"]).to_csv(os.path.join(out, f"table_eras_{tk}.csv"), index=False)

    B = pd.read_csv(os.path.join(RES, "breakeven_inputs.csv"))
    B["breakeven"] = ST.breakeven(B.W, B.L); p = B.stop_rate.median()
    base = {tk: D[D.era == s["base_era"]] for tk, D in days.items()}
    kc = {tk: ST.calibrate_k(base[tk], w0, p, s["calibration_grid"]) for tk in days}
    share = lambda tk, g: ST.stop_share(g, w0, kc[tk])   # noqa: E731
    D_s = days["SPY"]
    mult = {"QQQ 2021-22": share("QQQ", days["QQQ"][days["QQQ"].era == "2021-22"]) / share("QQQ", base["QQQ"]),
            "SPY 2008-09": share("SPY", D_s[D_s.era == "2008-09"]) / share("SPY", base["SPY"]),
            "SPY 2008 Q4": share("SPY", D_s[(D_s.date >= s["q4_2008"][0]) & (D_s.date <= s["q4_2008"][1])]) / share("SPY", base["SPY"])}
    for lab, m in mult.items():
        B[lab] = B.stop_rate * m
    B["q4_headroom"] = B.breakeven / B["SPY 2008 Q4"]
    B.to_csv(os.path.join(out, "table_breakeven.csv"), index=False)
    print("calibrated k:", {t: round(float(v), 3) for t, v in kc.items()}, "| multiples:", {t: round(float(v), 2) for t, v in mult.items()})
    print(B.round(4).to_string(index=False))

    import fig12_13_stress as F
    W, L = B.W.median(), B.L.median()
    F.fig12(days, kc, s, W, L, p, os.path.join(out, "fig12_stress_heat.png"))
    F.fig13(days, os.path.join(RES, "backtest_daily.csv"), s, w0, os.path.join(out, "fig13_stress_dist.png"))
    print("written to", out)


if __name__ == "__main__":
    main()
