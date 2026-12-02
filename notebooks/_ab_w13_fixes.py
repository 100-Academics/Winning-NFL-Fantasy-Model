"""A/B: third-party W13 board fixes (2026-12-02).

Problems (from the user's W13 board eye-test):
  * Drew Lock (SEA, IR, QB2) ranked ABOVE Sam Darnold (SEA, QB1).
  * Kyler Murray (MIN, backup QB2) projected like a full starter.
  * Kenneth Walker III (KC, RB1) + Emmett Johnson (KC, RB2) BOTH top-10 bellcows.

Three candidate fixes, A/B'd on the clean 2025 holdout (train 2016-23, test 2025):
  V1  vac self-exclusion — an Out/Doubtful player no longer adds their OWN
      trailing volume to their own vacated-opportunity row (self-boost bug in
      _attach_vacated; mostly live-panel but changes Doubtful-who-played rows).
  V2  depth-chart role rank — the player's rank (1=starter, 2=backup, 3+=depth)
      within (season, week, team, position), from the official depth chart.
      Directly separates QB1 vs QB2 and RB1 vs RB2.
  V3  weeks_since_last_played — the gap (weeks) between this row's week and the
      player's previous played week (a "return from absence" / cold-streak signal).
  V4  V1 + V2 + V3 combined.

Decision rule (standing): ship an arm only if it beats V0 on the 2025 holdout;
within the +/-0.01 rho noise band -> keep V0 (simpler wins). V1 is a correctness
fix and may be adopted on correctness if within noise (precedent: usage-order).

Run:  uv run python notebooks/_ab_w13_fixes.py
"""
from __future__ import annotations
import json, time
from pathlib import Path
import joblib
import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR

REPO = Path(__file__).resolve().parent.parent
T0 = time.time()

feat = pl.read_parquet(REPO / "data/processed/features.parquet")
payload = joblib.load(REPO / "models/models.joblib")
BASE = payload["meta"]["feature_columns"]
POS_TARGETS = payload["meta"]["pos_targets"]
POS = ["QB", "RB", "WR", "TE"]
assert all(c in feat.columns for c in ["season", "week", "position", "team", "player_id"])

# ============================================================ V1: vac self-exclusion
inj = (pl.read_parquet(REPO / "data/raw/injuries.parquet")
       .filter(pl.col("report_status").is_in(["Out", "Doubtful"]))
       .select(["season", "week", "team", "position", "gsis_id"])
       .cast({"season": pl.Int32, "week": pl.Int32}).unique())
vol = (feat.select(["season", "week", "player_id", "targets_tr3", "carries_tr3"])
       .unique().sort(["player_id", "season", "week"])
       .with_columns(pl.col(["targets_tr3", "carries_tr3"]).cast(pl.Float64).fill_null(0.0)))
j = (inj.rename({"gsis_id": "player_id"}).sort(["player_id", "season", "week"])
     .join_asof(vol, on="week", by=["player_id", "season"], strategy="backward"))
jv = j.filter(pl.col("targets_tr3").is_not_null())
vac = (jv.group_by(["season", "week", "team", "position"], maintain_order=True)
       .agg([pl.col("targets_tr3").sum().alias("vac_targets_tr3"),
             pl.col("carries_tr3").sum().alias("vac_carries_tr3"),
             pl.len().cast(pl.Int64).alias("n_vacated")]))
self_vac = (jv.select(["season", "week", "team", "position", "player_id",
                       pl.col("targets_tr3").alias("_st"),
                       pl.col("carries_tr3").alias("_sc"),
                       pl.lit(1, dtype=pl.Int64).alias("_sn")])
            .unique(subset=["season", "week", "team", "position", "player_id"]))
VAC = ["vac_targets_tr3", "vac_carries_tr3", "n_vacated"]
vac_fixed = (feat.select(["season", "week", "team", "position", "player_id"])
             .join(vac, on=["season", "week", "team", "position"], how="left")
             .join(self_vac, on=["season", "week", "team", "position", "player_id"], how="left"))
rem_n = pl.col("n_vacated") - pl.col("_sn").fill_null(0)
vac_fixed = (vac_fixed.with_columns([
    pl.when(rem_n > 0).then((pl.col("vac_targets_tr3") - pl.col("_st").fill_null(0.0)).clip(lower_bound=0.0)).otherwise(None).alias("vac_targets_tr3"),
    pl.when(rem_n > 0).then((pl.col("vac_carries_tr3") - pl.col("_sc").fill_null(0.0)).clip(lower_bound=0.0)).otherwise(None).alias("vac_carries_tr3"),
    pl.when(rem_n > 0).then(rem_n).otherwise(None).alias("n_vacated"),
]).drop(["_st", "_sc", "_sn"]))
print(f"V1 vac_fixed: {vac_fixed.height} rows; non-null vac rows={vac_fixed.filter(pl.col('n_vacated').is_not_null()).height}")

# ============================================================ V2: depth-chart role rank
dc = pl.read_parquet(REPO / "data/raw/depth_charts.parquet")
sched = pl.read_parquet(REPO / "data/raw/schedules.parquet")
SKILL = POS
pmap = {"Quarterback": "QB", "Running Back": "RB", "Wide Receiver": "WR", "Tight End": "TE"}
leg = (dc.filter(pl.col("week").is_not_null() & pl.col("position").is_in(SKILL)
                 & (pl.col("game_type").is_null() | (pl.col("game_type") == "REG")))
       .select(["season", "week", "club_code", "position", "gsis_id", "depth_team"])
       .with_columns(pl.col("depth_team").cast(pl.Int32))
       .rename({"club_code": "team", "gsis_id": "player_id"})
       .select(["season", "week", "team", "player_id", "position",
                pl.col("depth_team").alias("role_rank")]))
wd = (sched.filter(pl.col("game_type") == "REG")
      .select(["season", "week", "gameday"])
      .group_by(["season", "week"], maintain_order=True)
      .agg(pl.col("gameday").min().alias("first_day")))
new = (dc.filter(pl.col("dt").is_not_null() & pl.col("pos_name").is_in(list(pmap)))
       .with_columns(pl.col("pos_name").replace(pmap).alias("pos"))
       .select(["dt", "team", "gsis_id", "pos", "pos_rank"])
       .rename({"gsis_id": "player_id"})
       .with_columns(pl.col("dt").str.slice(0, 10).str.to_date().alias("tdate"))
       .drop("dt").sort(["team", "player_id", "pos", "tdate"]))
players = new.select(["team", "player_id", "pos"]).unique()
targets = (wd.select(["season", "week"]).join(players, how="cross")
           .join(wd.select(["season", "week", "first_day"]), on=["season", "week"], how="left")
           .with_columns(pl.col("first_day").str.to_date().alias("tdate")).drop("first_day"))
joined = targets.join_asof(new, on="tdate", by=["team", "player_id", "pos"], strategy="backward")
neww = (joined.filter(pl.col("pos_rank").is_not_null())
        .select(["season", "week", "team", "player_id", "pos", "pos_rank"])
        .rename({"pos": "position", "pos_rank": "role_rank"}))
all_dc = pl.concat([leg, neww], how="diagonal_relaxed")
dc_role = (all_dc.group_by(["season", "week", "team", "player_id"], maintain_order=True)
           .agg(pl.col("role_rank").min().alias("dc_role_rank")))
print(f"V2 dc_role: {dc_role.height} rows; 2025 non-null={dc_role.filter(pl.col('season')==2025).height}")

# ============================================================ V3: weeks_since_last_played
ws = (feat.filter(pl.col("position").is_in(POS))
      .select(["player_id", "season", "week"])
      .sort(["player_id", "season", "week"])
      .with_columns((pl.col("week") - pl.col("week").shift(1).over(["player_id", "season"]))
                   .alias("weeks_since_last_played")))
print(f"V3 weeks_since: {ws.height} rows; mean={ws['weeks_since_last_played'].mean():.3f}")

# ============================================================ assemble arms
def with_cols(base: pl.DataFrame, extra: dict[str, pl.DataFrame], cols: list[str]) -> pl.DataFrame:
    out = base
    for name, tbl in extra.items():
        if name in cols:
            out = out.join(tbl, on=["season", "week", "team", "position", "player_id"]
                           if name == "vac_fixed"
                           else (["season", "week", "team", "player_id"] if name == "dc_role"
                                 else ["player_id", "season", "week"]),
                           how="left", suffix=f"_{name}")
    return out

VACN = VAC  # names to replace for V1
TGT = []
for _ts in POS_TARGETS.values():
    for _t in _ts:
        if _t not in TGT and _t not in BASE:
            TGT.append(_t)
def arm_frame(use_vac, use_dc, use_ws):
    out = feat.select(["season", "week", "position", "team", "player_id", "player_display_name"]
                      + BASE + TGT)
    if use_vac:
        out = (out.drop(VACN)
               .join(vac_fixed.select(["season", "week", "team", "position", "player_id"] + VACN),
                     on=["season", "week", "team", "position", "player_id"], how="left"))
    if use_dc:
        out = out.join(dc_role, on=["season", "week", "team", "player_id"], how="left")
    if use_ws:
        out = out.join(ws, on=["player_id", "season", "week"], how="left")
    return out

ARMS = {
    "V0": dict(use_vac=False, use_dc=False, use_ws=False),
    "V1": dict(use_vac=True,  use_dc=False, use_ws=False),
    "V2": dict(use_vac=False, use_dc=True,  use_ws=False),
    "V3": dict(use_vac=False, use_dc=False, use_ws=True),
    "V4": dict(use_vac=True,  use_dc=True,  use_ws=True),
}
frames = {a: arm_frame(**kw) for a, kw in ARMS.items()}
for a, f in frames.items():
    extra = [c for c in f.columns if c not in BASE and c not in
             ["season","week","position","team","player_id","player_display_name"]]
    print(f"arm {a}: +{len(f.columns)-len(feat.columns)} cols {extra}")

train_mask = pl.col("season").is_in(list(range(2016, 2024)))
test_mask = pl.col("season") == 2025
early_mask = (pl.col("season") == 2025) & (pl.col("week") <= 4)
KEYS = ["season", "week", "position", "team", "player_id", "player_display_name"] + TGT

# Explicit feature column set per arm (targets never included).
ARM_COLS = {
    "V0": BASE,
    "V1": BASE,  # same columns, vac values corrected
    "V2": BASE + ["dc_role_rank"],
    "V3": BASE + ["weeks_since_last_played"],
    "V4": BASE + ["dc_role_rank", "weeks_since_last_played"],
}

def spear(p, a):
    if np.std(p) == 0 or np.std(a) == 0:
        return 0.0
    return float(spearmanr(p, a).statistic)

results = []
for pos in POS:
    for target in POS_TARGETS[pos]:
        row = {"pos": pos, "target": target}
        for arm, f in frames.items():
            sub = f.filter(pl.col("position") == pos)
            tr = sub.filter(train_mask); te = sub.filter(test_mask); ea = sub.filter(early_mask)
            cols = ARM_COLS[arm]
            Xtr = tr.select(cols).fill_null(0.0).to_numpy().astype(np.float32)
            Xte = te.select(cols).fill_null(0.0).to_numpy().astype(np.float32)
            Xe = ea.select(cols).fill_null(0.0).to_numpy().astype(np.float32)
            ytr = tr[target].to_numpy().astype(float)
            yte = te[target].to_numpy().astype(float)
            ye = ea[target].to_numpy().astype(float)
            p0 = payload["models"][f"{pos}/{target}"].get_params()
            m = HGBR(loss="squared_error", random_state=0, n_iter_no_change=10,
                     validation_fraction=0.1,
                     **{k: v for k, v in p0.items() if k not in
                        ("loss","random_state","n_iter_no_change","validation_fraction","quantile")})
            m.fit(Xtr, ytr)
            row[f"{arm}_mae"] = float(np.mean(np.abs(m.predict(Xte) - yte)))
            row[f"{arm}_rho"] = spear(m.predict(Xte), yte)
            row[f"{arm}_rho_early"] = spear(m.predict(Xe), ye)
        results.append(row)

def pooled(rows, arm, key):
    return float(np.mean([r[f"{arm}_{key}"] for r in rows]))

print(f"\n{'arm':4} {'pooled MAE':>12} {'pooled rho':>12} {'early rho':>12}")
for arm in ARMS:
    print(f"{arm:4} {pooled(results, arm, 'mae'):>12.4f} "
          f"{pooled(results, arm, 'rho'):>12.4f} "
          f"{pooled(results, arm, 'rho_early'):>12.4f}")

print("\nper-stat rho (V0 -> arms):")
for r in results:
    print(f"  {r['pos']}/{r['target']:22} V0={r['V0_rho']:+.4f} V1={r['V1_rho']:+.4f} "
          f"V2={r['V2_rho']:+.4f} V3={r['V3_rho']:+.4f} V4={r['V4_rho']:+.4f}")

out = {"generated": time.strftime("%Y-%m-%d %H:%M"),
       "split": "train 2016-23 | test 2025 (early = w1-4)",
       "arms": {a: len(ARM_COLS[a]) for a in ARMS},
       "pooled": {a: {"mae": pooled(results, a, "mae"), "rho": pooled(results, a, "rho"),
                      "rho_early": pooled(results, a, "rho_early")} for a in ARMS},
       "per_stat": results}
(REPO / "models/ab_w13_fixes_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"\nwrote models/ab_w13_fixes_report.json  ({time.time()-T0:.0f}s)")
