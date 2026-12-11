"""Figure 2. QQQ-S01..S10, one unit, hedge assignment policy: 12-month P&L and worst drawdown by start date.
Reads results/books/qqq_s_ten_policies.csv.gz."""
from common import data, rolling_figure

if __name__ == "__main__":
    S = data.qqq_s_books("hedge")
    S = S[(data.periods().reindex(S.index) != "forward").to_numpy()]
    rolling_figure(S, "fig02_qqq_rolling")
