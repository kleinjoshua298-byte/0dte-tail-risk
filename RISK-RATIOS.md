# Risk ratios: sources and formulas

This file gives, for each risk ratio in the paper (§7-8), its origin and the exact formula the code uses. The twelve standard ratios are computed by `metrics.table_metrics` ([src/zdte/metrics.py](src/zdte/metrics.py)). The five specialised ratios of §8 are in [src/zdte/score.py](src/zdte/score.py).

Several ratios differ from their textbook form. Every such difference is marked **Here:**. They come in three kinds:

- the threshold and risk-free rate are 0;
- drawdowns are additive rather than percentage;
- some ratios use a fixed window length.

## Notation

| Symbol | Meaning |
|---|---|
| $r_t$, $t = 1..T$ | Daily return on capital (daily P&L / capital). Every ratio below is scale-free, so the same values come out of daily P&L in dollars. |
| $\bar r$ | Mean daily return, $\frac1T\sum_t r_t$ |
| $A = 252\,\bar r$ | Annualised return (arithmetic; no compounding) |
| $q_p$ | The $p$-quantile of $r$ (linear interpolation, `numpy.quantile`) |
| $E_t = \sum_{s \le t} r_s$ | Cumulative P&L. It is **additive**: P&L is summed, not compounded. |
| $D_t = E_t - \max(0, \max_{s \le t} E_s)$ | Drawdown, $\le 0$. The running peak starts at 0. Drawdowns are in units of capital, not percent of peak. |
| $\mathrm{MDD} = -\min_t D_t$ | Maximum drawdown |
| $d_1, d_2, \dots$ | Drawdown episodes. Each is the depth ($\min D_t$) of one maximal run of days with $D_t < 0$ (`metrics.episodes`). |
| $\mathrm{LPM}_n = \frac1T\sum_t \max(-r_t, 0)^n$ | Lower partial moment of order $n$ about 0 |
| $m_t$ | Daily market return over the same sessions (Treynor only) |

The threshold and the risk-free rate are both 0 throughout, and annualisation uses 252 sessions.

## The twelve standard ratios

### 1. STARR (stable tail-adjusted return ratio)
- **Source:** Martin, R. D., Rachev, S. T. and Siboulet, F. (2003), "Phi-alpha optimal portfolios and extreme risk management", *Wilmott Magazine*, November, 70-83.
- **Formula:**
  $$\mathrm{ES}_{5\%} = -\operatorname{mean}\{r_t : r_t \le q_{0.05}\}, \qquad \mathrm{STARR} = \frac{A}{\sqrt{252}\;\mathrm{ES}_{5\%}} = \frac{\sqrt{252}\,\bar r}{\mathrm{ES}_{5\%}}$$
- **Here:** the risk tables use the quantile form of expected shortfall shown above. The heatmaps (`metrics.pool_metrics`) instead average the worst $\lceil 0.05\,T \rceil$ days (paper eq. 8).
- **Code:** `metrics.starr`, `table_metrics["starr"]`.

### 2-3. Kappa-3 and Kappa-4
- **Source:** Kaplan, P. D. and Knowles, J. A. (2004), "Kappa: A generalized downside risk-adjusted performance measure", *Journal of Performance Measurement* 8(3), 42-54.
- **Formula:**
  $$\kappa_n = \frac{\bar r}{\mathrm{LPM}_n^{1/n}}, \qquad n = 3, 4$$
- **Here:** the threshold is 0, and the value is per day (not annualised). $\kappa_2$ would be the Sortino ratio before annualising.
- **Code:** `table_metrics["kappa3"]`, `["kappa4"]`.

### 4. Tail ratio
- **Source:** a practitioner measure, e.g. `tail_ratio` in Quantopian's open-source *empyrical* / *pyfolio* libraries.
- **Formula:**
  $$\text{Tail} = \frac{|q_{0.95}|}{|q_{0.05}|}$$
- **Code:** `table_metrics["tail"]`.

### 5. Gain-to-pain ratio
- **Source:** Schwager, J. D. (2012), *Hedge Fund Market Wizards*, Wiley. Schwager defines it on monthly returns.
- **Formula:**
  $$\mathrm{GPR} = \frac{\sum_t r_t}{\sum_{t:\,r_t<0} |r_t|}$$
- **Here:** two versions are reported:
  - `gpr`, on daily returns, as written above;
  - `gpr_monthly`, the same formula on the sums of consecutive 21-session blocks $M_j$. A short trailing block is kept. The value is $+\infty$ when no block loses.
- **Code:** `table_metrics["gpr"]`, `["gpr_monthly"]`.

### 6. Omega ratio
- **Source:** Keating, C. and Shadwick, W. F. (2002), "A universal performance measure", *Journal of Performance Measurement* 6(3), 59-84.
- **Formula** at threshold 0:
  $$\Omega = \frac{\sum_{t:\,r_t>0} r_t}{\sum_{t:\,r_t<0} |r_t|}$$
  It equals $\mathrm{GPR} + 1$.
- **Code:** `table_metrics["omega"]`.

### 7. Burke ratio
- **Source:** Burke, G. (1994), "A sharper Sharpe ratio", *Futures* 23(3). Also in Bacon (2008), below.
- **Formula:**
  $$\text{Burke} = \frac{A}{\sqrt{\sum_i d_i^2}}$$
- **Here:** the risk-free rate is 0, and the episodes $d_i$ are additive drawdown depths.
- **Code:** `table_metrics["burke"]`.

### 8. Martin ratio (Ulcer performance index)
- **Source:** Martin, P. G. and McCann, B. B. (1989), *The Investor's Guide to Fidelity Funds*, Wiley. This is where the Ulcer index is defined.
- **Formula:**
  $$\text{Ulcer} = \sqrt{\tfrac1T \textstyle\sum_t D_t^2}, \qquad \text{Martin} = \frac{A}{\text{Ulcer}}$$
- **Here:** $D_t$ is the additive drawdown, not the percentage drawdown from peak.
- **Code:** `table_metrics["martin"]`.

### 9. Rolling Sterling ratio
- **Source:** the Sterling ratio is attributed to Deane Sterling Jones and documented in Bacon (2008), below. The textbook version divides annual return by the average annual maximum drawdown minus 10 %.
- **Formula:** the same calculation is repeated over windows $w$ of 63 sessions, stepping 5 sessions at a time:
  - inside each window, drawdowns restart at 0 and the window's episodes are $d^{(w)}_i$;
  - each window's value is
  $$\text{Sterling}_w = \frac{252\,\bar r_w}{\operatorname{mean}_i |d^{(w)}_i|}$$
  - the reported values are the median (`rolling_sterling_median`), the 10th percentile (`rolling_sterling_p10`) and the last window (`rolling_sterling_last`). A window with no drawdown has no value; the median and 10th percentile skip it.
- **Here:** there is no 10 % offset, and the window and step are fixed.
- A whole-sample variant, $A / \operatorname{mean}$ of the three deepest $|d_i|$, is also returned as `sterling` (the "Sterling (worst 3)" column).
- **Code:** `table_metrics["rolling_sterling_median"]`, `["rolling_sterling_p10"]`, `["rolling_sterling_last"]`, `["sterling"]`.

### 10. Recovery factor
- **Source:** a practitioner measure, standard in trading-system performance reports.
- **Formula:**
  $$\text{Recovery} = \frac{\sum_t r_t}{\mathrm{MDD}}$$
- The related MAR ratio, $A / \mathrm{MDD}$, is returned as `mar`.
- **Code:** `table_metrics["recovery"]`, `["mar"]`.

### 11. Treynor ratio
- **Source:** Treynor, J. L. (1965), "How to rate management of investment funds", *Harvard Business Review* 43(1), 63-75.
- **Formula:**
  $$\beta = \frac{\operatorname{cov}(r, m)}{\operatorname{var}(m)}, \qquad \text{Treynor} = \frac{A}{\beta}$$
- **Here:**
  - the risk-free rate is 0;
  - $m$ is the daily return of the strategy's underlying over the same sessions;
  - the code takes the covariance with $1/(T-1)$ and the variance with $1/T$, as the paper's code did. The two differ by a factor $T/(T-1)$, i.e. by $1/(T-1)$ relative (about 0.1-0.2 % for 500-1,000 sessions).
- **Code:** `table_metrics(r, market)["treynor"]`, `["beta"]`.

### 12. R² of the equity curve
- **Source:** a practitioner measure of how straight the cumulative P&L is. It is related to the K-ratio of Kestner, L. (1996), "Getting a handle on true performance", *Futures*, January.
- **Formula:** the squared correlation between $E_t$ and $t$, i.e. the $R^2$ of a straight-line fit of cumulative P&L on time:
  $$R^2 = \operatorname{corr}(t, E_t)^2$$
- **Code:** `metrics.r_squared`, `table_metrics["r2"]`.

## The five specialised ratios (§8)

These are built on top of standard measures and need inputs that are not published in `results/` (see the README). Formulas are as in [src/zdte/score.py](src/zdte/score.py).

### Ziemba
- **Source:** the paper's own construction. It is named after Ziemba, W. T. (2005), "The symmetric downside-risk Sharpe ratio", *Journal of Portfolio Management* 32(1), 108-122, but it is not that ratio. It starts from the Sortino ratio: Sortino, F. A. and Price, L. N. (1994), "Performance measurement in a downside risk framework", *Journal of Investing* 3(3), 59-64.
- **Formula:** a Sortino ratio penalised for left skew. With $\mathrm{DD} = \sqrt{\mathrm{LPM}_2}$ and $\gamma$ the sample skewness (`pandas` adjusted estimator):
  $$\text{Ziemba} = \frac{A / (\sqrt{252}\,\mathrm{DD})}{1 + \max(0, -\gamma)}$$
- **Code:** `score.ziemba`.

### Kazemi
- **Source:** Kazemi, H., Schneeweis, T. and Gupta, R. (2004), "Omega as a performance measure", *Journal of Performance Measurement* 8(3), 16-25.
- **Formula:** Omega above a per-day hurdle $\tau_t$:
  $$\text{Kazemi} = \frac{\sum_t \max(r_t - \tau_t, 0)}{\sum_t \max(\tau_t - r_t, 0)}$$
- **Here:** $\tau_t$ is that day's fill cost divided by capital: \$1 per fill on the ETF roots, \$5 on the index roots and NQ.
- **Code:** `score.kazemi`.

### Shadow Martin
- **Source:** the paper's own construction, a Martin ratio on intraday lows.
- **Formula:** let $w_t \le 0$ be the day's worst intraday mark on capital, bounded by the close ($w_t \le r_t$). Then:
  $$S_t = \min\!\big(E_{t-1} + w_t - \max(0, \max_{s<t} E_s),\; 0\big), \qquad \text{Shadow ulcer} = \sqrt{\tfrac1T \textstyle\sum_t S_t^2}, \qquad \text{Shadow Martin} = \frac{A}{\text{Shadow ulcer}}$$
- **Code:** `score.shadow_drawdown`, `score.shadow_ulcer`, `score.shadow_martin`.

### Regime DD
- **Source:** the paper's own construction.
- **Formula:** call a day *high* when its opening implied move is above the root's median. Then
  $$\text{Regime DD} = \frac{\Pr(D_t < 0 \mid \text{high})}{\Pr(D_t < 0 \mid \text{low})}$$
  Below 1 means the strategy spends less of the high-implied-move days under water.
- **Code:** `score.regime_dd`.

### TRPER
- **Source:** the paper's own construction.
- **Formula:** return per unit of IV skew. The slope $s$ is the OLS slope of implied volatility on $\log(K/S)$ over strikes with $|\log(K/S)| \le 2\%$, measured at the strategy's entry minutes and averaged over traded days:
  $$\text{TRPER} = \frac{A}{|s|}$$
- **Code:** `score.skew_slope`, `score.trper`.

## The 1-100 score

How the 17 fields above combine into the score (with the train → holdout consistency factor) is documented in the module docstring of [src/zdte/score.py](src/zdte/score.py).

## General reference

Bacon, C. R. (2008), *Practical Portfolio Performance Measurement and Attribution*, 2nd ed., Wiley. It covers most of the drawdown- and downside-based ratios above (Burke, Martin, Sterling, Kappa, Omega) in one place.
