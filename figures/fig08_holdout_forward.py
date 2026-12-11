"""Figure 8. Figure 5 one period later: gates and ranking on holdout values, right = the same ten books over the forward
paper-trading sessions (top small line there = the actual gain over the forward window, not annualised).
  (a) train-only risk score (rows) x holdout STARR (columns), colour = median ES 5%.
  (b) holdout simulated DSR (columns) x holdout R² (rows), colour = median share of complete 21-session months positive.
Reads results/pools/naked_NQ.{history,forward}.csv.gz, capital.csv, risk_score.csv."""
from common import SCORE_GATES, STARR_GATES_HOLDOUT, nq_table, quantile_gates
from fig05_main_charts import main_charts

if __name__ == "__main__":
    F = nq_table(forward=True)
    a = ("starr_ho", STARR_GATES_HOLDOUT, "minimum holdout STARR", "score", SCORE_GATES, "minimum train-only risk score", False)
    b = ("dsrsim_ho", quantile_gates(F.dsrsim_ho), "minimum holdout simulated DSR", "r2_ho", quantile_gates(F.r2_ho),
         "minimum holdout R²", True)
    n = F.attrs["forward_sessions"]
    main_charts(F, a, b, "ho", "fw", ("HOLDOUT (2025-07 to 2026-09-18): picking period", f"FORWARD ({n} sessions): same ten books"),
                "fig08_holdout_forward", months_from_zero=True)
