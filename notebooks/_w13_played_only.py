"""Compute the W13 PLAYED-ONLY score (skip logged players with no actual row).

Follows ``notebooks/_w11_played_only.py``: keeps the live holdout chart and
week-by-week table on a single consistent played-only population across W1-W13,
while recording the B5 zeroed-inclusive full-log view (n=373, 88 zeroed) as
metadata on the same entry.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from src.holdout import POS_TARGETS, SCORE, _load_features, _stats

REPO = Path(__file__).resolve().parent.parent
SEASON, WEEK = 2026, 13
LOG_PATH = REPO / "models" / "holdout_log.jsonl"
SCORE_PATH = REPO / "models" / "holdout_score.json"


def _block(d: dict[str, list[float]]) -> dict:
    return {
        "n": len(d["actual"]),
        "actual_mean_pts": round(float(np.mean(d["actual"])), 2),
        "model": _stats(d["model"], d["actual"]),
        "last_game": _stats(d["last_game"], d["actual"]),
        "trailing3": _stats(d["trailing3"], d["actual"]),
    }


def main() -> None:
    entries: dict[str, dict] = {}
    for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("season") == SEASON and e.get("week") == WEEK:
            entries[e["player_id"]] = e

    feat = _load_features()
    actual = feat.filter((pl.col("season") == SEASON) & (pl.col("week") == WEEK))
    actual_by = {r["player_id"]: r for r in actual.to_dicts()}

    stat_names = sorted({t for ts in POS_TARGETS.values() for t in ts})
    feat_season = feat.filter(pl.col("season") == SEASON).sort(
        ["player_id", "season", "week"]
    )
    for s in stat_names:
        if s in feat_season.columns:
            feat_season = feat_season.with_columns(
                pl.col(s).shift(1).over(["player_id", "season"]).alias(s + "_bg"),
                (
                    pl.col(s)
                    .shift(1)
                    .over(["player_id", "season"])
                    .rolling_mean(3, min_samples=1)
                    .over(["player_id", "season"])
                    .alias(s + "_bg3")
                ),
            )
    base_by = {
        r["player_id"]: r
        for r in feat_season.filter(pl.col("week") == WEEK).to_dicts()
    }

    agg: dict[str, list[float]] = {
        "model": [],
        "actual": [],
        "last_game": [],
        "trailing3": [],
    }
    per_pos: dict[str, dict[str, list[float]]] = {}
    n_played = n_zero = 0
    logged_at = None
    for pid, e in entries.items():
        logged_at = e.get("logged_at")
        pos = e["position"]
        targets = POS_TARGETS.get(pos, [])
        if not targets:
            continue
        a = actual_by.get(pid)
        if a is None:
            n_zero += 1
            continue
        n_played += 1
        actual_pts = sum(SCORE.get(s, 0.0) * float(a.get(s) or 0.0) for s in targets)
        model_pts = sum(
            SCORE.get(s, 0.0) * float(e["preds"].get(s) or 0.0) for s in targets
        )
        b = base_by.get(pid, {})
        last_pts = sum(
            SCORE.get(s, 0.0) * float(b.get(s + "_bg") or 0.0) for s in targets
        )
        tr3_pts = sum(
            SCORE.get(s, 0.0) * float(b.get(s + "_bg3") or 0.0) for s in targets
        )
        for name, val in (
            ("model", model_pts),
            ("actual", actual_pts),
            ("last_game", last_pts),
            ("trailing3", tr3_pts),
        ):
            agg[name].append(val)
            per_pos.setdefault(pos, {}).setdefault(name, []).append(val)

    a_blk = _block(agg)

    def fmt(x: dict) -> str:
        return f"{x['mae']:6.2f}/{x['rmse']:<5.1f}/{x['spearman']:+.3f}"

    print(f"W13 PLAYED-ONLY  n={n_played}  (zero-skipped={n_zero})")
    for pos in POS_TARGETS:
        if pos in per_pos:
            d = _block(per_pos[pos])
            print(
                f"{pos:<4}{d['n']:>5}   {fmt(d['model'])}  "
                f"{fmt(d['last_game'])}  {fmt(d['trailing3'])}"
            )
    print(
        f"ALL  {a_blk['n']:>5}   {fmt(a_blk['model'])}  "
        f"{fmt(a_blk['last_game'])}  {fmt(a_blk['trailing3'])}"
    )
    beats = a_blk["model"]["mae"] < min(
        a_blk["trailing3"]["mae"], a_blk["last_game"]["mae"]
    )
    print("BEATS BOTH on MAE:", beats)

    existing = json.loads(SCORE_PATH.read_text(encoding="utf-8"))
    prev_w13 = existing.get("weeks", {}).get(f"{SEASON}_w{WEEK:02d}", {})
    zeroed_meta = prev_w13.get("full_log_zeroed_inclusive")
    if zeroed_meta is None and prev_w13.get("n_zeroed", 0) > 0:
        zeroed_meta = {
            "n_scored": prev_w13["n_scored"],
            "n_zeroed": prev_w13["n_zeroed"],
            "aggregate": prev_w13["aggregate"],
        }

    entry = {
        "season": SEASON,
        "week": WEEK,
        "scoring": "ESPN Standard (non-PPR)",
        "n_logged": len(entries),
        "n_scored": n_played,
        "n_zeroed": 0,
        "zero_skipped": n_zero,
        "logged_at": logged_at,
        "note": (
            f"Played-only view (n={n_played}, consistent population with W1-W12 on "
            f"the live chart). Full pre-injury-report log had {len(entries)} players "
            f"({n_zero} zeroed non-appearances)."
        ),
        "positions": {
            pos: _block(per_pos[pos]) for pos in POS_TARGETS if pos in per_pos
        },
        "aggregate": a_blk,
    }
    if zeroed_meta is not None:
        entry["full_log_zeroed_inclusive"] = zeroed_meta
    existing["weeks"][f"{SEASON}_w{WEEK:02d}"] = entry
    SCORE_PATH.write_text(json.dumps(existing, indent=2, default=str), encoding="utf-8")
    print(f"-> wrote played-only {SEASON}_w{WEEK:02d} to {SCORE_PATH}")


if __name__ == "__main__":
    main()
