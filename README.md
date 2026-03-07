# Algothon 2026: Man Group Track (5th Place)

### Reverse-Engineering the Alpha: De-anonymization & Noise Recovery

This repository contains the portfolio optimization engine and forensic data analysis developed for the **Imperial College Algothon**. Our team secured **5th place** in the Man Group track by moving beyond standard optimization to reverse-engineer the underlying synthetic dataset.

---

## 🚀 Executive Summary

The challenge provided 10 anonymized instruments. While most teams treated these as abstract vectors, we successfully **mapped each instrument to its real-world ETF/Crypto counterpart** by cross-correlating provided time series with public market data. This allowed us to build a more robust, informed allocation strategy.

## 🛠️ The Allocation Engine

I built a constrained allocation engine (Long-only, $\sum w_i = 1$) designed to maximize out-of-sample (OOS) Sharpe. The framework compared and blended several quantitative approaches:

* **Mean-Variance (MVO):** Maximized Sharpe using multiple rolling lookback windows (21d to 252d) and Ledoit-Wolf regularized covariance matrices.
* **Risk Parity & Min-Var:** Prioritized inverse risk allocation to provide stability against noisy return estimates and regime shifts.
* **Ensemble Blending:** To mitigate single-model reliance, we blended top-performing methods via walk-forward backtests.

## 🔍 Noise Modeling

When live performance deviated from our real-market backtests, we performed a deep-dive into the OOS degradation. We uncovered two critical obfuscation layers used by Man Group:

1. **Timeline Mismatch:** The OOS testing window dated back to Jan 2025, a significantly longer horizon than the 3-month period initially assumed.
2. **Synthetic Noise:** By running comparative analysis against raw market data, I identified complex noise functions:
* **Staircase Piecewise** errors.
* **Sigmoid Error** functions layered on Gaussian noise.



**The Result:** I successfully modelled this noise and fitted segmented regressions to recover the true underlying signals. Although the competition deadline arrived before full integration, the diagnostic phase was verified by industry mentors.

---

## 🏆 Side Quests

* **SIG Poker Tournament:** Secured a **Top 30** finish (first-ever tournament).
* **HRT Plank-off:** Last man standing in a **4+ minute plank-off** against the Hudson River Trading dev team.

## 👥 The Team

* **Yuyao Xie**
* **Zaahir Ali**
* **Sampanna Raut**
* **Jayden Liu**

*Huge thanks to Man Group, Lorenzo Greco and Timothy F. N. Chan, as well as the Imperial College Algorithmic Trading Society  for an incredible event.*
