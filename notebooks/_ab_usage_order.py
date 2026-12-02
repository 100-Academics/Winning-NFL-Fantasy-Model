"""A/B: usage-share trailing computed over WEEK-SORTED rows (vs scrambled order).

Finding (2026-12-01, W13 logging): `_usage_trailing` computed its tr3/s2d
windows with `.over(player_id, season)`, which follows PHYSICAL row order —
but the usage table arrives from `load_usage` (`.sort().unique(subset=...)`),
and in polars 1.44 `unique()` returns hash-ordered rows. So the "trailing 3"
windowed over 3 ARBITRARY weeks of the season, and the values were
NON-DETERMINISTIC between identical panel builds (verified: two identical
`_build_scheduled_panel(2026, 13)` calls differ in racr_tr3 by up to 17.5,
wopr_tr3 by 0.39, air_yards_share_tr3 by 0.35, target_share_tr3 by 0.17;
the s2d cols differ in a few rows). Same bug class the audit#3 snap-order
fix already handled for snap_pct_* (re-sort before the trailing).

Because this changes the PLAYED-WEEK (training) features, it is A/B'd on the
clean 2025 holdout before adoption (standing decision rule):

  V0  usage tr3/s2d as the current shipped features.parquet (scrambled order)
  V1  usage tr3/s2d recomputed over (player_id, season, week)-sorted rows

All other features, splits, grid, and zero-fill are identical.

Decision rule: ship only if it beats V0 on the 2025 holdout; if basically the
same (within the ±0.01 rho noise bar), adopt on CORRECTNESS if it is the
correct order (precedent: the snap-order fix, audit #3).

Run:  uv run python notebooks/_ab_usage_order.py
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR

from src import features as F
from src.model import (
    POS_TARGETS, TRAIN_SEASONS, VAL_SEASONS, TEST_SEASONS,
    feature_columns, _split, _mae, _rmse, _spearman, _grid,
)
from src.clean import PROCESSED_DIR, RAW_DIR

REPO = pathlib.Path(__file__).resolve().parent.parent
MODELS = REPO / "models"
GRID = _grid(quick=False)  # the same 24-config grid the shipped model used
USAGE8 = [f"{c}_{w}" for c in F.USAGE_COLS for w in ("tr3", "s2d")]
print(f"grid: {len(GRID)} configs | split train {TRAIN_SEASONS} val {VAL_SEASONS} test {TEST_SEASONS}")

feat_v0 = pl.read_parquet(PROCESSED_DIR / "features.parquet")  # current (scrambled) usage
fc = feature_columns(feat_v0)
assert set(USAGE8) <= set(fc), "usage cols missing from model feature set?"
print(f"features: {feat_v0.height} rows x {len(fc)} cols")

# --- V1: corrected usage values (week-sorted trailing), same raw rows ---
usage = F.load_usage(RAW_DIR)  # same rows as at features-build time
g_new = usage.sort(["player_id", "season", "week"]).with_columns([
    F._trailing(["player_id"], c, 3).alias(f"{c}_tr3") for c in F.USAGE_COLS
] + [
    F._s2d_rate(["player_id"], c).alias(f"{c}_s2d") for c in F.USAGE_COLS
]).select(["season", "week", "player_id", *USAGE8])
feat_v1 = (feat_v0.drop(USAGE8)
           .join(g_new, on=["season", "week", "player_id"], how="left"))

diff_cols = [c for c in fc if not feat_v0.select(c).equals(feat_v1.select(c))]
print("cols that differ between V0/V1 feature frames:", diff_cols)
assert set(diff_cols) <= set(USAGE8), "unexpected columns changed"


def make_X(sub: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return sub.select(cols).fill_null(0.0).to_numpy().astype(np.float32)


def train_arm(feat: pl.DataFrame) -> dict:
    out = {}
    for pos, targets in POS_TARGETS.items():
        splits = _split(feat, pos)
        cols = [c for c in fc if splits["train"][c].drop_nulls().unique().len() >= 2]
        Xtr = make_X(splits["train"], cols)
        Xva = make_X(splits["val"], cols)
        Xte = make_X(splits["test"], cols)
        for target in targets:
            ytr = splits["train"].select(target).to_series().to_numpy().astype(np.float64)
            yva = splits["val"].select(target).to_series().to_numpy().astype(np.float64)
            yte = splits["test"].select(target).to_series().to_numpy().astype(np.float64)
            best = None
            for p in GRID:
                m = HGBR(loss="squared_error", random_state=0, **p)
                m.fit(Xtr, ytr)
                va = float(np.abs(m.predict(Xva) - yva).mean())
                if best is None or va < best[0]:
                    best = (va, p)
            m = HGBR(loss="squared_error", random_state=0, **best[1])
            m.fit(Xtr, ytr)
            pred = m.predict(Xte)
            out[f"{pos}/{target}"] = {"mae": round(_mae(pred, yte), 3),
                                      "rmse": round(_rmse(pred, yte), 3),
                                      "rho": round(_spearman(pred, yte), 4),
                                      "n_cols": len(cols),
                                      "pred": pred, "actual": yte}
    return out


print("\n[V0] scrambled-order usage (current) ...")
V0 = train_arm(feat_v0)
print("[V1] week-sorted usage (corrected)    ...")
V1 = train_arm(feat_v1)


def pool(arms):
    pred = np.concatenate([arms[k]["pred"] for k in arms])
    act = np.concatenate([arms[k]["actual"] for k in arms])
    return round(_mae(pred, act), 3), round(_spearman(pred, act), 4)


keys = [f"{p}/{t}" for p, ts in POS_TARGETS.items() for t in ts]
print("\n" + "=" * 78)
print(f"{'pos/target':<26}{'V0 scr':>9}{'V1 corr':>9}   |  dMAE  dRHO")
print("-" * 78)
for k in keys:
    print(f"{k:<26}{V0[k]['mae']:>9.2f}{V1[k]['mae']:>9.2f}   |  "
          f"{V1[k]['mae']-V0[k]['mae']:+7.2f}  {V1[k]['rho']-V0[k]['rho']:+7.4f}")
print("-" * 78)
p0 = pool(V0); p1 = pool(V1)
print(f"{'POOLED MAE':<26}{p0[0]:>9.2f}{p1[0]:>9.2f}   |  {p1[0]-p0[0]:+7.2f}")
print(f"{'POOLED rho':<26}{p0[1]:>9.4f}{p1[1]:>9.4f}   |  {p1[1]-p0[1]:+7.4f}")
print("=" * 78)

# early-season slice (weeks 1-4 of 2025): where ordering errors bite hardest
def early_rho(feat: pl.DataFrame, arm: dict) -> dict:
    out = {}
    for pos, targets in POS_TARGETS.items():
        splits = _split(feat, pos)
        te = splits["test"]
        mask = te["week"].to_numpy() <= 4
        if int(mask.sum()) == 0:
            continue
        for target in targets:
            key = f"{pos}/{target}"
            yte = te.select(target).to_series().to_numpy().astype(np.float64)
            pred = arm[key]["pred"]
            if pred.shape[0] != te.height:
                continue
            out[key] = round(_spearman(pred[mask], yte[mask]), 4)
    return out
er0, er1 = early_rho(feat_v0, V0), early_rho(feat_v1, V1)
er0m = round(np.nanmean(list(er0.values())), 4) if er0 else float("nan")
er1m = round(np.nanmean(list(er1.values())), 4) if er1 else float("nan")
print(f"early-season (2025 wk1-4) mean rho: V0 {er0m:+.4f} -> V1 {er1m:+.4f}")

dm = sum(1 for k in keys if V1[k]["mae"] < V0[k]["mae"])
dr = sum(1 for k in keys if V1[k]["rho"] > V0[k]["rho"])
print(f"stats with MAE < V0 : {dm}/16")
print(f"stats with rho > V0 : {dr}/16")

report = {
    "note": ("A/B on clean 2025 holdout. V0 = usage tr3/s2d as built by the "
             "current (scrambled-order) _usage_trailing; V1 = same rows "
             "week-sorted before the trailing. All else identical (grid, "
             "splits, zero-fill)."),
    "split": {"train": TRAIN_SEASONS, "val": VAL_SEASONS, "test": TEST_SEASONS},
    "V0_scr": {k: {x: V0[k][x] for x in ("mae", "rmse", "rho", "n_cols")} for k in keys},
    "V1_corr": {k: {x: V1[k][x] for x in ("mae", "rmse", "rho", "n_cols")} for k in keys},
    "pooled": {"V0": list(p0), "V1": list(p1)},
    "early_mean_rho": {"V0": er0m, "V1": er1m},
    "wins_vs_V0": {"mae": dm, "rho": dr},
}
(MODELS / "ab_usage_order_report.json").write_text(json.dumps(report, indent=2))
print(f"\n-> {MODELS / 'ab_usage_order_report.json'}")
