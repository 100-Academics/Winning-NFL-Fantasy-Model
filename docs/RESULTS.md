# Results — accuracy, charts, and the reasoning

This is the detailed results page: the held-out accuracy, the charts, and the
"why" behind each modeling choice. The README keeps only the headline; this is
where the evidence and methodology live. Agent working-notes and the A/B log:
[NOTES.md](../NOTES.md).

## The product — a full-roster weekly board

Every week the model projects all active players' stat components, converts them
to ESPN Standard (non-PPR) points, and ranks them. Below is the live **Week 14,
2026** board in full — top-10 per offensive position plus the D/ST matchup board
for all 30 active teams (ARI/DAL on bye), with the most recently scored weeks
(W13 + W12) recap'd at the top.

![Week 14, 2026 board — full](week14_board.png)

## Held-out accuracy (clean 2025)

On the clean **2025 holdout** — the model was **never fit on 2025** — **12 of
16** position-stat models beat *both* naive baselines (last-game and trailing-3
average) on MAE. The edge is largest on headline yardage: QB passing yards MAE
**53.0** vs **81.0 / 75.5** for the two baselines. The model's Spearman ranking
is positive on all 16 stats. The 4 that don't win on raw MAE are the
ultra-sparse TD counts (QB rushing TD, RB/WR/TE receiving TD), where "last week
was 0" or a flat prior is a strong null.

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
peeking at the answer). It beats **both** baselines on MAE in **10 of 12**
scored weeks on the consistent played-only population (W7 and W8 are the two
losses, both to trailing-3; on W13's full pre-injury-report log including 88
zeroed non-appearances, `n=373`, model MAE is 3.91 vs last 3.68 / tr3 3.15). It
also produces a real ranking — Spearman **0.64–0.77** against actuals — while
the naive baselines are a single constant for every player in week 1 and trail
across the full season. This is the real test.

![2026 live holdout — week by week](holdout_2026.png)

## Live 2026 vs the FantasyPros consensus

We don't just beat naive baselines. We beat the *expert consensus*. On the same
live 2026 weeks (`w1–w5, w7–w13`), we compare our pre-kickoff log against the
FantasyPros top-10 boards for each position, same players, same ESPN-Standard
(non-PPR) scoring:

![Live 2026 head-to-head vs the FantasyPros consensus](fantasypros_2026.png)

| Position | Weekly points MAE (ours / FP) | Spearman ρ (ours / FP) | Top-5 decision (ours / FP) |
|:--|:--|:--|:--|
| **QB** | **6.12** / 6.43 | **+0.35** / +0.32 | 19.5 / **19.9** |
| **RB** | **6.60** / 6.72 | +0.27 / **+0.31** | **19.1** / 19.0 |
| **WR** | 6.57 / **6.32** | +0.08 / **+0.12** | **13.5** / 13.3 |
| **TE** | **4.42** / 4.56 | **+0.28** / +0.25 | **8.6** / 8.5 |

We win 3 of 4 positions on points MAE and top-5 decision (WR is the one we
trail on MAE; RB and WR on Spearman). Pooled across the field (`n = 476`
player-weeks): points MAE **5.93 vs 6.00**, RMSE 7.48 vs **7.43**, Spearman
**+0.524 vs +0.519**. The edge is real but modest. This is a top-10 head-to-head
(the FP free-tier cap), not a full-roster comparison, and the opponent is an
aggregate of expert projections, not a single pick.

Repro:

```bash
uv run python -m src.fetch_fantasypros --season 2026 --weeks 1 2 3 4 5 7 8 9 10 11 12 13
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
