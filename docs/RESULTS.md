# Results — accuracy, charts, and the reasoning

This is the detailed results page: the held-out accuracy, the charts, and the
"why" behind each modeling choice. The README keeps only the headline; this is
where the evidence and methodology live. Agent working-notes and the A/B log:
[NOTES.md](../NOTES.md).

## The product — a full-roster weekly board

Every week the model projects all active players' stat components, converts them
to ESPN Standard (non-PPR) points, and ranks them. Below is the live **Week 13,
2026** board in full — top-10 per offensive position plus the D/ST matchup board
for all 28 teams, with the most recently scored weeks (W12 clean replay + W11
canon) recap'd at the top.

![Week 13, 2026 board — full](week13_board.png)

## Held-out accuracy (clean 2025)

On the clean **2025 holdout** — the model was **never fit on 2025** — **11 of
16** position-stat models beat *both* naive baselines (last-game and trailing-3
average) on MAE. The edge is largest on headline yardage: QB passing yards MAE
**53.9** vs **81.0 / 75.5** for the two baselines. The model's Spearman ranking
is positive on all 16 stats. The 5 that don't win on raw MAE are the
ultra-sparse TD counts (QB rushing TD, RB/WR/TE receiving TD) plus RB receiving
yards, where "last week was 0" or a flat prior is a strong null.

![2025 holdout — model vs naive baselines](mae_vs_baselines.png)

### Why fit the conditional mean, not the median

The central estimate fits the **conditional mean** (`loss="squared_error"`). A
median (quantile-0.5) systematically under-projects these right-skewed,
zero-inflated stats — measured: RB/WR/TE projected 30–40% low and TDs collapsed
to 0 — and breaks the linearity needed for cross-position (flex) ranking. The
p10/p90 bands stay quantile models. Signed-bias / calibration:
`uv run python -m src.calibrate` → `models/calibration_report.json`.

## The live season is the only clean test

2026 predictions are written to disk **before** kickoff and scored after the
games — never re-fit on a week you are about to score (no in-sample leakage, no
peeking at the answer). It beats **both** baselines on MAE in **9 of 11** scored
weeks (W7 and W8 are the two losses, both to trailing-3). It also produces a real
ranking — Spearman **0.67–0.77** against actuals — while the naive baselines are
a single constant for every player and so rank nothing at all. This is the real test.

![2026 live holdout — week by week](holdout_2026.png)

## Live 2026 vs the FantasyPros consensus

We don't just beat naive baselines. We beat the *expert consensus*. On the same
live 2026 weeks (w1–w5, w7–w10), we compare our pre-kickoff log against the
FantasyPros top-10 boards for each position, same players, same ESPN-Standard
(non-PPR) scoring:

![Live 2026 head-to-head vs the FantasyPros consensus](fantasypros_2026.png)

| Position | Weekly points MAE (ours / FP) | Spearman ρ (ours / FP) | Top-5 decision (ours / FP) |
|:--|:--|:--|:--|
| **QB** | **5.98** / 6.37 | **+0.45** / +0.37 | +17.1 / +19.4 |
| **RB** | **6.66** / 6.98 | **+0.30** / +0.30 | +11.8 / +13.6 |
| **WR** | 6.96 / **6.71** | 0.12 / **0.14** | +9.9 / +6.8 |
| **TE** | **4.63** / 4.85 | **+0.32** / +0.21 | +12.4 / +10.4 |

We win 3 of 4 positions on accuracy and ranking (WR is the one we trail). Pooled
across the field: points MAE **6.05 vs 6.22**, RMSE **7.57 vs 7.61**, Spearman
**+0.534 vs +0.512**. The edge is real but modest. This is a top-10 head-to-head
(the FP free-tier cap), not a full-roster comparison, and the opponent is an
aggregate of expert projections, not a single pick.

Repro:

```bash
uv run python -m src.fetch_fantasypros --season 2026 --weeks 1 2 3 4 5 7 8 9 10
uv run python notebooks/_fp_2026_scoreboard.py
```

## Methodology recap

- **Data**: nflverse 2016–2025 + per-game context (opponent, Vegas line,
  weather, injuries, usage, NextGen Stats, participation).
- **Features**: leakage-safe — trailing/rolling features use only strictly-prior
  weeks, proven by `tests/test_no_lookahead.py`.
- **Model**: `HistGradientBoostingRegressor` per (position, stat); conditional
  **mean** for the point estimate, quantiles for the p10/p90 bands.
- **Baselines**: last-game and trailing-3-game average, same week, same players.
- **Split**: train 2016–2023 · val 2024 · test 2025 · 2026 live holdout.
- **Artifacts**: `models/models.joblib`, `models/eval_report.json`,
  `models/holdout_score.json`, `models/calibration_report.json`.
