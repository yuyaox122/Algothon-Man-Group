#!/usr/bin/env python3
"""
Man-Imperial Algothon 2026 — Backtest Engine
=============================================
Backtests a portfolio with specified weights to compute Sharpe ratio
and other risk-adjusted performance metrics.

Constraints from challenge:
  - weights >= 0 (long-only)
  - sum(weights) = 1.0 (fully invested)
  - Objective: maximize out-of-sample Sharpe = mean(return) / std(return)
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


BACKTEST_START = "2025-01-01"
BACKTEST_END  = "2025-12-31"
# ─── Configuration ────────────────────────────────────────────────────────────
DATA_DIR = "C:\\Users\\yuyao\\Programming\\Algothon\\data"

# ══════════════════════════════════════════════════════════════════════════════
#  YOUR WEIGHTS — EDIT THESE (from challenge template defaults for now)
# ══════════════════════════════════════════════════════════════════════════════
USER_WEIGHTS = {
    "INSTRUMENT_1":  9.193898e-03,
    "INSTRUMENT_2":  3.373372e-02,
    "INSTRUMENT_3":  4.667139e-08,
    "INSTRUMENT_4":  0.1316403,
    "INSTRUMENT_5":  8.691073e-14,
    "INSTRUMENT_6":  0.5562726,
    "INSTRUMENT_7":  0.2691595,
    "INSTRUMENT_8":  5.131997e-14,
    "INSTRUMENT_9":  1.838395e-20,
    "INSTRUMENT_10": 1.372238e-11,
}
# ══════════════════════════════════════════════════════════════════════════════

instruments = [f"INSTRUMENT_{i}" for i in range(1, 11)]

# ─── Load Data ────────────────────────────────────────────────────────────────
prices  = pd.read_csv(f"{DATA_DIR}/prices.csv",    parse_dates=["date"]).set_index("date")
signals = pd.read_csv(f"{DATA_DIR}/signals.csv",   parse_dates=["date"]).set_index("date")
volumes = pd.read_csv(f"{DATA_DIR}/volumes.csv",   parse_dates=["date"]).set_index("date")
cash    = pd.read_csv(f"{DATA_DIR}/cash_rate.csv",  parse_dates=["date"]).set_index("date")
prices  = prices.loc[BACKTEST_START:BACKTEST_END]
signals = signals.loc[BACKTEST_START:BACKTEST_END]
volumes = volumes.loc[BACKTEST_START:BACKTEST_END]
cash    = cash.loc[BACKTEST_START:BACKTEST_END]

returns = prices[instruments].pct_change().dropna()

print("=" * 78)
print("  MAN-IMPERIAL ALGOTHON 2026 — BACKTEST ENGINE")
print("=" * 78)
print(f"  Price data : {returns.index[0].date()} → {returns.index[-1].date()}  ({len(returns)} days)")
print(f"  Instruments: {len(instruments)}")
print()

# ─── Validate Weights ────────────────────────────────────────────────────────
w = np.array([USER_WEIGHTS[inst] for inst in instruments])
assert all(v >= 0 for v in w), "All weights must be >= 0"
assert abs(w.sum() - 1.0) < 1e-6, f"Weights must sum to 1.0, got {w.sum():.6f}"

print("  YOUR WEIGHTS:")
print("  " + "-" * 40)
for inst in instruments:
    print(f"    {inst:<15} {USER_WEIGHTS[inst]:.4f}")
print(f"    {'SUM':<15} {w.sum():.4f}")
print()

# ─── Compute Portfolio Returns (static weights, daily) ───────────────────────
port_returns = (returns[instruments] * w).sum(axis=1)

# ─── Risk-Free Rate ──────────────────────────────────────────────────────────
rf_daily = cash["1mo"].reindex(returns.index, method="ffill").bfill() / 100 / 252
excess_returns = port_returns - rf_daily

# ─── Core Metrics Function ───────────────────────────────────────────────────
def calc_metrics(rets, rf=None, label=""):
    ann_ret  = rets.mean() * 252
    ann_vol  = rets.std() * np.sqrt(252)
    sharpe   = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0

    cum = (1 + rets).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak
    max_dd = dd.min()
    max_dd_date = dd.idxmin()

    trough_idx = dd.values.argmin()
    recovery_vals = cum.values[trough_idx:]
    peak_val = peak.values[trough_idx]
    recovered = np.where(recovery_vals >= peak_val)[0]
    recovery_days = int(recovered[0]) if len(recovered) > 0 else None

    down = rets[rets < 0]
    sortino = ann_ret / (down.std() * np.sqrt(252)) if len(down) > 1 else 0.0
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0
    win_rate = (rets > 0).mean()

    ex_sharpe = None
    if rf is not None:
        ex = rets - rf
        ex_sharpe = ex.mean() * 252 / (ex.std() * np.sqrt(252)) if ex.std() > 1e-12 else 0.0

    return {
        "label": label, "ann_ret": ann_ret, "ann_vol": ann_vol,
        "sharpe": sharpe, "ex_sharpe": ex_sharpe, "sortino": sortino,
        "calmar": calmar, "max_dd": max_dd, "max_dd_date": max_dd_date,
        "recovery_days": recovery_days, "win_rate": win_rate,
        "best_day": rets.max(), "worst_day": rets.min(),
        "total_ret": cum.iloc[-1] - 1, "cum_series": cum, "dd_series": dd,
    }

# ─── Full-Sample Backtest ────────────────────────────────────────────────────
m = calc_metrics(port_returns, rf_daily, "Full Sample")

print("═" * 78)
print("  FULL-SAMPLE BACKTEST RESULTS")
print("═" * 78)
print(f"  Period          : {returns.index[0].date()} → {returns.index[-1].date()}")
print(f"  Total Return    : {m['total_ret']:>10.2%}")
print(f"  Annualized Ret  : {m['ann_ret']:>10.2%}")
print(f"  Annualized Vol  : {m['ann_vol']:>10.2%}")
print(f"  ─────────────────────────────────────")
print(f"  Sharpe Ratio    : {m['sharpe']:>10.3f}   ← challenge metric (ret / std)")
print(f"  Excess Sharpe   : {m['ex_sharpe']:>10.3f}   (over risk-free)")
print(f"  Sortino Ratio   : {m['sortino']:>10.3f}")
print(f"  Calmar Ratio    : {m['calmar']:>10.3f}")
print(f"  ─────────────────────────────────────")
print(f"  Max Drawdown    : {m['max_dd']:>10.2%}   on {m['max_dd_date'].date()}")
print(f"  Recovery (days) : {m['recovery_days'] if m['recovery_days'] else 'not recovered':>10}")
print(f"  Win Rate        : {m['win_rate']:>10.2%}")
print(f"  Best Day        : {m['best_day']:>10.2%}")
print(f"  Worst Day       : {m['worst_day']:>10.2%}")
print()

# ─── Rolling Sharpe (1-year window) ──────────────────────────────────────────
rolling_window = 252
rolling_mean = port_returns.rolling(rolling_window).mean() * 252
rolling_std  = port_returns.rolling(rolling_window).std() * np.sqrt(252)
rolling_sharpe = (rolling_mean / rolling_std).dropna()

print("  ROLLING 1-YEAR SHARPE (sampled):")
print("  " + "-" * 40)
sample_dates = rolling_sharpe.index[::max(len(rolling_sharpe)//12, 1)][-12:]
for d in sample_dates:
    print(f"    {d.date()}  :  {rolling_sharpe.loc[d]:.3f}")
print(f"  Current (latest): {rolling_sharpe.iloc[-1]:.3f}")
print()

# ─── Out-of-Sample Split (70/30) ─────────────────────────────────────────────
split = int(len(returns) * 0.01)
train_rets = (returns.iloc[:split][instruments] * w).sum(axis=1)
test_rets  = (returns.iloc[split:][instruments] * w).sum(axis=1)
rf_train = rf_daily.iloc[:split]
rf_test  = rf_daily.iloc[split:]

m_train = calc_metrics(train_rets, rf_train, "In-Sample")
m_test  = calc_metrics(test_rets,  rf_test,  "Out-of-Sample")

print("═" * 78)
print("  TRAIN / TEST SPLIT (70% / 30%)")
print("═" * 78)
print(f"  {'Metric':<20} {'In-Sample':>14} {'Out-of-Sample':>14}")
print(f"  {'-'*20} {'-'*14} {'-'*14}")
for key, fmt in [("ann_ret",".2%"), ("ann_vol",".2%"), ("sharpe",".3f"),
                  ("sortino",".3f"), ("max_dd",".2%"), ("calmar",".3f"), ("win_rate",".2%")]:
    v1 = m_train[key]; v2 = m_test[key]
    label = {"ann_ret":"Ann. Return","ann_vol":"Ann. Vol","sharpe":"Sharpe",
             "sortino":"Sortino","max_dd":"Max DD","calmar":"Calmar","win_rate":"Win Rate"}[key]
    print(f"  {label:<20} {v1:>14{fmt}} {v2:>14{fmt}}")
print(f"  {'Period':<20} {str(returns.index[0].date()):>14} {str(returns.index[split].date()):>14}")
print(f"  {'':<20} {'→ '+str(returns.index[split-1].date()):>14} {'→ '+str(returns.index[-1].date()):>14}")
print()

# ─── Yearly Breakdown ────────────────────────────────────────────────────────
print("═" * 78)
print("  YEARLY PERFORMANCE")
print("═" * 78)
print(f"  {'Year':<8} {'Return':>10} {'Vol':>10} {'Sharpe':>10} {'MaxDD':>10}")
print(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

yearly = port_returns.groupby(port_returns.index.year)
for year, grp in yearly:
    yr_ret = grp.mean() * 252
    yr_vol = grp.std() * np.sqrt(252)
    yr_sharpe = yr_ret / yr_vol if yr_vol > 1e-12 else 0
    yr_cum = (1 + grp).cumprod()
    yr_dd = ((yr_cum - yr_cum.cummax()) / yr_cum.cummax()).min()
    print(f"  {year:<8} {yr_ret:>10.2%} {yr_vol:>10.2%} {yr_sharpe:>10.3f} {yr_dd:>10.2%}")
print()

# ─── Per-Instrument Contribution Analysis ────────────────────────────────────
print("═" * 78)
print("  INSTRUMENT CONTRIBUTION ANALYSIS")
print("═" * 78)
print(f"  {'Instrument':<15} {'Weight':>8} {'Ann.Ret':>10} {'Ann.Vol':>10} {'Sharpe':>10} {'Contrib':>10}")
print(f"  {'-'*15} {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

for i, inst in enumerate(instruments):
    inst_ret = returns[inst].mean() * 252
    inst_vol = returns[inst].std() * np.sqrt(252)
    inst_sharpe = inst_ret / inst_vol if inst_vol > 1e-12 else 0
    weighted_ret = inst_ret * w[i]
    print(f"  {inst:<15} {w[i]:>8.2%} {inst_ret:>10.2%} {inst_vol:>10.2%} {inst_sharpe:>10.3f} {weighted_ret:>10.2%}")

port_ann_ret = port_returns.mean() * 252
port_ann_vol = port_returns.std() * np.sqrt(252)
port_sharpe  = port_ann_ret / port_ann_vol
print(f"  {'PORTFOLIO':<15} {w.sum():>8.2%} {port_ann_ret:>10.2%} {port_ann_vol:>10.2%} {port_sharpe:>10.3f} {port_ann_ret:>10.2%}")
print()

# ─── Correlation Matrix ──────────────────────────────────────────────────────
corr = returns[instruments].corr()
print("═" * 78)
print("  CORRELATION MATRIX")
print("═" * 78)
header = "             " + "".join([f" {i+1:>6}" for i in range(10)])
print(header)
for i, inst in enumerate(instruments):
    row = f"  INST_{i+1:>2}     "
    for j in range(10):
        row += f" {corr.iloc[i,j]:>6.2f}"
    print(row)
print()

# ─── Signal Analysis (latest) ────────────────────────────────────────────────
print("═" * 78)
print("  LATEST TREND SIGNALS (" + str(signals.index[-1].date()) + ")")
print("═" * 78)
print(f"  {'Instrument':<15} {'trend4':>10} {'trend8':>10} {'trend16':>10} {'trend32':>10} {'Avg':>10}")
print(f"  {'-'*15} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

for inst in instruments:
    vals = [signals[f"{inst}_{lb}"].iloc[-1] for lb in ["trend4", "trend8", "trend16", "trend32"]]
    avg = np.nanmean(vals)
    print(f"  {inst:<15} {vals[0]:>10.4f} {vals[1]:>10.4f} {vals[2]:>10.4f} {vals[3]:>10.4f} {avg:>10.4f}")
print()

# ─── Benchmark Comparisons ───────────────────────────────────────────────────
print("═" * 78)
print("  BENCHMARK COMPARISONS")
print("═" * 78)

# Equal weight
ew = returns[instruments].mean(axis=1)
m_ew = calc_metrics(ew, rf_daily, "Equal Weight")

# Inverse vol (rolling 126-day)
vols = returns[instruments].rolling(126).std()
inv_vols = 1.0 / vols
inv_vol_w = inv_vols.div(inv_vols.sum(axis=1), axis=0)
iv_rets = (returns[instruments] * inv_vol_w.shift(1)).dropna().sum(axis=1)
m_iv = calc_metrics(iv_rets, rf_daily.reindex(iv_rets.index), "Inverse Vol")

# Best single instrument
best_sharpe, best_name = 0, ""
for inst in instruments:
    s = returns[inst].mean() * 252 / (returns[inst].std() * np.sqrt(252))
    if s > best_sharpe:
        best_sharpe, best_name = s, inst

print(f"  {'Strategy':<25} {'Ann.Ret':>10} {'Ann.Vol':>10} {'Sharpe':>10} {'MaxDD':>10}")
print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
print(f"  {'→ Your Weights':<25} {m['ann_ret']:>10.2%} {m['ann_vol']:>10.2%} {m['sharpe']:>10.3f} {m['max_dd']:>10.2%}")
print(f"  {'Equal Weight (1/N)':<25} {m_ew['ann_ret']:>10.2%} {m_ew['ann_vol']:>10.2%} {m_ew['sharpe']:>10.3f} {m_ew['max_dd']:>10.2%}")
print(f"  {'Inverse Vol':<25} {m_iv['ann_ret']:>10.2%} {m_iv['ann_vol']:>10.2%} {m_iv['sharpe']:>10.3f} {m_iv['max_dd']:>10.2%}")
bi_ret = returns[best_name].mean()*252
bi_vol = returns[best_name].std()*np.sqrt(252)
bi_dd  = ((1+returns[best_name]).cumprod().pipe(lambda c: (c-c.cummax())/c.cummax())).min()
print(f"  {'Best: '+best_name:<25} {bi_ret:>10.2%} {bi_vol:>10.2%} {best_sharpe:>10.3f} {bi_dd:>10.2%}")
print()

# ─── Sensitivity: ±5% Weight Shifts ──────────────────────────────────────────
print("═" * 78)
print("  SENSITIVITY: ±5% WEIGHT SHIFT (proportional redistribution)")
print("═" * 78)
print(f"  {'Shift':<30} {'Sharpe':>10} {'Δ Sharpe':>10}")
print(f"  {'-'*30} {'-'*10} {'-'*10}")

base_sharpe = m['sharpe']
ret_arr = returns[instruments].values

for i, inst in enumerate(instruments):
    w_up = w.copy()
    shift = 0.05
    if w_up[i] + shift <= 1.0:
        others_sum = w_up.sum() - w_up[i]
        remaining = 1.0 - (w_up[i] + shift)
        if others_sum > 1e-10:
            scale = remaining / others_sum
            for j in range(len(w_up)):
                if j != i:
                    w_up[j] *= scale
            w_up[i] += shift
        pr = ret_arr @ w_up
        s = pr.mean() * 252 / (pr.std() * np.sqrt(252))
        print(f"  {inst + ' +5%':<30} {s:>10.3f} {s - base_sharpe:>+10.3f}")
print()

# ─── Final Summary ───────────────────────────────────────────────────────────
print("═" * 78)
print("  FINAL VERDICT")
print("═" * 78)
print(f"  Your portfolio Sharpe (full):  {m['sharpe']:.3f}")
print(f"  Your portfolio Sharpe (OOS):   {m_test['sharpe']:.3f}")
print(f"  Equal-weight Sharpe:           {m_ew['sharpe']:.3f}")
delta = m['sharpe'] - m_ew['sharpe']
if delta > 0:
    print(f"  ✓ You BEAT equal weight by    {delta:+.3f}")
else:
    print(f"  ✗ You TRAIL equal weight by   {delta:+.3f}")
print()
print("  Done.")

def get_sharpe_over_period(start, end):
    """
    Return the Sharpe ratio for the portfolio between start and end dates (inclusive).
    """
    period_returns = returns.loc[start:end]
    port_returns_period = (period_returns[instruments] * w).sum(axis=1)
    rf_period = cash["1mo"].reindex(port_returns_period.index, method="ffill").bfill() / 100 / 252
    ann_ret = port_returns_period.mean() * 252
    ann_vol = port_returns_period.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0
    return sharpe

# Example usage:
period_sharpe = get_sharpe_over_period(BACKTEST_START, BACKTEST_END)
print(f"Sharpe over {BACKTEST_START} to {BACKTEST_END}: {period_sharpe:.4f}")