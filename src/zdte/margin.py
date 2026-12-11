"""Margin requirements and the capital a book is scaled by.

Naked index / ETF options: Reg-T, max(p x S - OTM, 0.10 x K) + premium, p = 0.15 for broad-based indexes and ETFs (0.20 is the stricter ETF
house rate). Options on futures: a SPAN-style scan, max(scan x S - OTM, floor x S), plus premium where the caller adds it. Spreads: width -
credit + wing cost. Sized capital = 95th percentile of the book's positive daily peak requirement."""
import numpy as np


def otm_amount(spot, strike, call):
    return np.maximum(np.where(call, np.asarray(strike) - spot, spot - np.asarray(strike)), 0.0)


def reg_t_naked(spot, strike, call, premium, p=0.15, mult=100.0):
    """Reg-T requirement of one short contract, premium included."""
    return (np.maximum(p * spot - otm_amount(spot, strike, call), 0.10 * np.asarray(strike)) + premium) * mult


def span_naked(spot, strike, call, scan=0.04, floor=0.005, mult=100.0):
    """SPAN-style scan requirement of one short option on a future (premium not included)."""
    return np.maximum(scan * spot - otm_amount(spot, strike, call), floor * spot) * mult


def spread_requirement(width, credit, wing_ask, mult=100.0):
    """Credit spread: width - credit + wing cost, never negative. width in points."""
    return max(abs(width) * mult - credit * mult + wing_ask * mult, 0.0)


def peak_two_sided(put_path, call_path):
    """Daily peak of the larger side: arrays days x intraday samples for puts and calls."""
    return np.maximum(np.asarray(put_path), np.asarray(call_path)).max(axis=-1)


def sized_capital(daily_peak, q=95):
    """Capital that covers the book's daily peak requirement on q% of the days it trades."""
    pk = np.asarray(daily_peak, float)
    return float(np.percentile(pk[pk > 0], q))
