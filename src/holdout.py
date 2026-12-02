"""Clean-holdout logging + scoring for the LIVE season (2026).

Why this exists
---------------
NOTES.md (2026-09-30) established that the 2024-25 test split is NO LONGER a
clean holdout: we diagnosed the median-bias on it, so the mean-fit change is
validated on data the model-selection process saw. The one genuinely clean
holdout is **this season's live weeks, logged before kickoff** — a prediction
written to disk with a timestamp, scored against actuals only after the game.

This module is that mechanism, in two explicitly separated steps:

  1. **log**   — predict a (season, week) with the saved model and append the
                 predictions + a wall-clock timestamp to
                 ``models/holdout_log.jsonl``. Run BEFORE the games of that
                 week are played. For weeks already in the data the actuals
                 are already known, so the log is a *replay* of what we would
                 have predicted (still a valid clean prediction, since the
                 model + features were frozen before 2026); the timestamp is
                 recorded so we can audit it.

  2. **score** — read the log, join the actuals from
                 ``data/processed/features.parquet`` (populated by
                 ``--refresh`` / ``download_data`` after the games), and
                 report MAE / RMSE / Spearman per position and aggregate,
                 against the same standard-1-PPR scoring as ``src.bench`` and
                 the two naive baselines (last_game, trailing3) computed the
                 same way.

Design rules (keep the holdout honest):
  * The log is APPEND-ONLY. Re-logging a (season, week) appends a new entry
    with a fresh timestamp; scoring uses the LATEST entry per player.
  * Predictions here are the MAIN model only (no rookie-prior blend), so the
    holdout isolates the central-estimate change under test. The blend is
    applied on top by the predict CLI for display.
  * Count stats are clipped at 0 at prediction time (same rule as
    ``src.predict._clip_pred``) so the logged values are what we'd show.
  * ``score`` never writes to the log; it only reads it + reads actuals.

Usage
-----
    # BEFORE the games: log a week's predictions (the clean act)
    uv run python -m src.holdout --season 2026 --week 4 --log

    # AFTER the games (once actuals are in features.parquet): score it
    uv run python -m src.holdout --season 2026 --week 4 --score

    # both at once (log then score) — only sensible for an already-played week
    uv run python -m src.holdout --season 2026 --week 3 --log --score

Run:  uv run python -m src.holdout
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import pathlib
import sys

import joblib
import numpy as np
import polars as pl
from scipy.stats import rankdata

from src.clean import PROCESSED_DIR, RAW_DIR, TARGET_COLS, attach_schedule_context
from src.model import MODELS_DIR, POS_TARGETS, HEADLINE
from src import features as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ESPN Standard (non-PPR) scoring — the user's league (src.scoring, single
# source of truth). Was a "standard 1-PPR" table (0.10/yard passing, 6/pass-TD,
# +1 PPR) until 2026-10-22; those scores are archived in
# models/holdout_score_1ppr_archive.json.
from src.scoring import SCORING_LABEL, ESPN_STANDARD as SCORE

COUNT_STATS = {"passing_tds", "rushing_tds", "receiving_tds", "receptions",
               "passing_interceptions"}
LOG_PATH = MODELS_DIR / "holdout_log.jsonl"
SCORE_PATH = MODELS_DIR / "holdout_score.json"

# Room cap (W13 board fix 2026-12-02): within a (team, position) room, a
# backup's (dc_role_rank>=2) projected points are capped at this fraction of
# the designated starter's (dc_role_rank==1) points. Encodes "only one starts"
# — the backups' trailing stats freeze at full-snap values from when they were
# playing, so the model alone can't separate QB1/QB2 or RB1/RB2 (measured W13:
# Lock 18.7 > Darnold 17.8; Murray 17.8 > Cousins). 0.5 = a backup typically
# gets about half the starter's volume. Live-path lineup correction (verified
# by hand on the live panel), not a trained feature.
BACKUP_ROOM_CAP = 0.5


# --------------------------------------------------------------------------- #
# Prediction (main model only, count-stats clipped)
# --------------------------------------------------------------------------- #
def _clip(v: float, target: str) -> float:
    return 0.0 if (target in COUNT_STATS and v < 0.0) else v


def _pts_from_preds(preds: dict) -> float:
    """Total ESPN-standard points for a stat-prediction dict."""
    return sum(SCORE.get(k, 0.0) * v for k, v in preds.items())


def _apply_room_cap(out: list[dict], role_by_id: dict) -> list[dict]:
    """Cap each backup's (dc_role_rank>=2) points at BACKUP_ROOM_CAP x the
    designated starter's (dc_role_rank==1) points in the same (team, position)
    room, scaling all their stat predictions proportionally (points are a linear
    combo of stats, so this hits the target exactly). Guarantees the starter
    ranks above the backup in the same room.

    A room with NO designated starter (the starter was dropped by the
    eligibility filter, e.g. a returning RB1 who is INA) is left uncapped — the
    backup is the de facto starter. Players with no depth-chart role (null) are
    also left uncapped. Live-path lineup correction only; trained features are
    untouched.
    """
    from collections import defaultdict
    rooms: dict[tuple, list[dict]] = defaultdict(list)
    for p in out:
        role = role_by_id.get(p["player_id"])
        if role is not None and role >= 2:
            rooms[(p.get("team"), p["position"])].append(p)

    for (team, pos), backups in rooms.items():
        starter_pts = 0.0
        for p in out:
            if (p.get("team") == team and p["position"] == pos
                    and role_by_id.get(p["player_id"]) == 1):
                starter_pts = max(starter_pts, _pts_from_preds(p["preds"]))
        if starter_pts <= 0:
            continue  # no designated starter in the room -> no cap
        cap = BACKUP_ROOM_CAP * starter_pts
        for p in backups:
            cur = _pts_from_preds(p["preds"])
            if cur > cap > 0:
                scale = cap / cur
                p["preds"] = {k: _clip(v * scale, k) for k, v in p["preds"].items()}
    return out


def _load_payload() -> dict:
    p = MODELS_DIR / "models.joblib"
    if not p.exists():
        raise SystemExit(f"models not found at {p}; run `uv run python -m src.model` first.")
    return joblib.load(p)


def _load_features() -> pl.DataFrame:
    p = PROCESSED_DIR / "features.parquet"
    if not p.exists():
        raise SystemExit(
            f"features not found at {p}; run `uv run python -m src.features` first "
            f"(or `predict --refresh` for an upcoming week).")
    return pl.read_parquet(p)


def _build_scheduled_panel(season: int, week: int) -> pl.DataFrame:
    """Construct feature rows for an UPCOMING (unplayed) week, leakage-safe.

    The pipeline's panel only contains PLAYED weeks (``player_weekly_stats`` is
    an outcomes table). To predict a future week *before kickoff*, we feed the
    pipeline's OWN ``build_features_from`` a synthetic season: all PLAYED weeks
    of the season plus one DUMMY row at the target week. Because every feature
    is computed as ``value.shift(1)`` within the season (``.over([.., season])``),
    the target row's trailing features depend only on the played weeks — the
    dummy's own stats (a copy of the last played week) are shifted OUT of every
    window, so nothing leaks. We then keep just the target-week row.

    Uses strictly-prior data: roster (this season's played weeks), the week's
    schedule (pre-game), and trailing player/team/NextGen features from the
    season's played weeks. Returns one row per (player, week) for the games.
    """
    pw = pl.read_parquet(RAW_DIR / "player_weekly_stats.parquet")
    sched = pl.read_parquet(RAW_DIR / "schedules.parquet")
    team = pl.read_parquet(RAW_DIR / "team_weekly_stats.parquet")
    ngs_p = pl.read_parquet(RAW_DIR / "nextgen_passing.parquet")
    ngs_r = pl.read_parquet(RAW_DIR / "nextgen_receiving.parquet")
    ngs_ru = pl.read_parquet(RAW_DIR / "nextgen_rushing.parquet")

    pos4 = ["QB", "RB", "WR", "TE"]
    # full target set (attach_schedule_context selects all of these)
    TARGETS = list(TARGET_COLS)

    games = sched.filter((pl.col("season") == season) & (pl.col("week") == week))
    if games.height == 0:
        return pl.DataFrame()
    # teams actually scheduled this week (drives who is on the panel)
    sched_set = set(games["away_team"].to_list()) | set(games["home_team"].to_list())
    # team -> (game_id, opponent_team) for THIS week's game (both away and home sides)
    team_map = (pl.concat([
        games.select(pl.col("away_team").alias("team"),
                     pl.col("home_team").alias("opponent_team"), "game_id"),
        games.select(pl.col("home_team").alias("team"),
                     pl.col("away_team").alias("opponent_team"), "game_id"),
    ], how="diagonal")
        .unique(subset=["team"], keep="first"))

    def _add_dummy(df: pl.DataFrame, key: str, stats: list[str]) -> pl.DataFrame:
        """Append one dummy row at ``week`` per ``key`` (last-played stats + target-week game)."""
        played = df.filter(pl.col("week") < week)
        if played.height == 0:
            return df
        # identity cols to carry on the dummy row (team needed for game assignment,
        # player_display_name/position needed by the feature pipeline)
        ident = [c for c in ["player_display_name", "position", "position_group", "team"]
                 if c in played.columns and c != key]
        last = (played.sort([key, "week"]).unique(subset=[key], keep="last")
                .select([key] + ident + [s for s in stats if s in played.columns]))
        # assign the target-week game for each key's team
        if "team" in last.columns:
            last = last.join(team_map, on="team", how="left")
        last = last.with_columns(pl.lit(week).alias("week"), pl.lit(season).alias("season"))
        return pl.concat([df, last], how="diagonal")

    # --- player panel: played weeks + dummy target row (last-played stats as dummy)
    players = (pw.filter((pl.col("season") == season)
                         & (pl.col("week") < week)
                         & pl.col("position").is_in(pos4))
               .select(["season", "week", "player_id", "player_display_name",
                        "position", "position_group", "team", "opponent_team", "game_id"]
                       + TARGETS))
    panel = _add_dummy(players, "player_id", TARGETS)
    # keep only players on a team scheduled this week (their dummy row has the
    # target-week game_id; others have a null/other-week game and would not line up)
    panel = panel.filter(pl.col("team").is_in(sched_set))

    # --- team stats: played weeks + dummy target row per scheduled team
    teams = team.filter((pl.col("season") == season) & (pl.col("week") < week)
                        & pl.col("team").is_in(sched_set))
    teams = _add_dummy(teams, "team",
                       ["passing_yards", "rushing_yards", "receiving_yards"])

    # --- NextGen: pass the FULL-season NGS table (all weeks that exist) to
    #     build_features_from, which computes trailing tr3 on these rows and
    #     joins to the panel by (season, week, player). A player gets a tr3
    #     value at week W ONLY if the NGS table has a row at (player, W). For
    #     the upcoming (live) target week no one has that week's NGS row yet
    #     (NGS lags one week), so NGS features are null for everyone — exactly
    #     what the real pipeline produces for an unplayed week. Do NOT filter
    #     to week<target or add a dummy; that mis-places the trailing window.
    def _ngs(df: pl.DataFrame, stats: list[str]) -> pl.DataFrame:
        d = df.filter(pl.col("season") == season)
        if d.height == 0:
            return d
        keep = [s for s in stats if s in d.columns]
        d = d.select(["season", "week", "player_display_name"] + keep)
        # The unplayed target week has no NGS row yet, so the (season, week,
        # player) join in _attach_nextgen nulls out every ngs_* feature (and the
        # model reads them as 0) — which collapsed elite QB/WR/RB projections on
        # the live board (e.g. Mahomes 272 -> 44 passing yds). Add a dummy NGS
        # row at the target week per player (a copy of the player's last-played
        # NGS values, shifted OUT of the trailing window) so ngs_*_tr3 at the
        # target week = the mean of the played weeks — exactly what the
        # played-week path produces. Reuses _add_dummy (NGS has no 'team'
        # column, so no game-map join is applied).
        d = _add_dummy(d, "player_display_name", keep)
        return d

    ngs = {
        "passing": _ngs(ngs_p, ["completion_percentage", "avg_time_to_throw",
                                "aggressiveness", "avg_completed_air_yards"]),
        "receiving": _ngs(ngs_r, ["avg_cushion", "avg_separation",
                                  "percent_share_of_intended_air_yards", "catch_percentage"]),
        "rushing": _ngs(ngs_ru, ["efficiency", "rush_yards_over_expected_per_att",
                                 "avg_time_to_los"]),
    }

    # --- attach pre-game schedule context FIRST (its final select keeps only
    #     static cols and DROPS any trailing features, so this must run before
    #     build_features_from, which adds them — same order as the real pipeline)
    panel = attach_schedule_context(panel, sched.filter(pl.col("season") == season))

    # --- usage shares: played weeks + dummy target row (same leakage logic as
    #     the NGS dummy: the dummy's own values are shifted OUT of the trailing
    #     window, so tr3/s2d at the target week = mean of the played weeks)
    usage = (pw.filter((pl.col("season") == season)
                       & (pl.col("week") < week)
                       & (pl.col("position").is_in(pos4))
                       & (pl.col("season_type") == "REG"))
             .select(["season", "week", "player_id", *F.USAGE_COLS])
             .sort(["player_id", "season", "week"])
             .unique(subset=["season", "week", "player_id"]))
    usage = _add_dummy(usage, "player_id", F.USAGE_COLS)

    # --- snap shares: played weeks + dummy target row. snap_counts.parquet has
    #     NO row for the unplayed target week, so without a dummy the
    #     (season, week, name) left-join in _attach_snap_shares nulls out
    #     snap_pct_tr3/s2d for EVERYONE on the live board (read as 0.0) — the
    #     exact bug NGS hit on W4 (Mahomes 272 -> 44). Add a dummy row at the
    #     target week per player (a copy of the last-played offense_pct, shifted
    #     OUT of the trailing window) so snap_pct_tr3/s2d at the target week =
    #     the mean of the played weeks — exactly what the played-week path
    #     produces. (Filtered to the target season first, like the NGS path, so
    #     _add_dummy's last-played pick is unambiguous.)
    snaps = F.load_snap_counts(RAW_DIR)
    if snaps.height:
        snaps = snaps.filter(pl.col("season") == season)
        snaps = _add_dummy(snaps, "player_display_name", ["offense_pct"])

    # --- prior-season rows (for the _prev_season_bridge feature): the bridge
    #     aggregates the panel per season and tags season S as the PRIOR-season
    #     features of S+1. The live panel above has ONLY the current season's
    #     rows, so the bridge found no prior-season rows and all 7 prev_season_*
    #     columns silently became 0.0 on the live board (the same class of bug
    #     NGS/snap hits). Add the prior season's full player rows: they live in
    #     their own (player_id, season) window partition, so they add no
    #     lookahead to the current season's features — they only feed the
    #     bridge. (Rookies have no prior-season rows -> null -> 0, as intended.)
    prior = (pw.filter((pl.col("season") == season - 1)
                       & pl.col("position").is_in(pos4))
             .select(["season", "week", "player_id", "player_display_name",
                      "position", "position_group", "team", "opponent_team", "game_id"]
                     + TARGETS))
    if prior.height:
        panel = pl.concat([panel, prior], how="diagonal")

    # --- run through the SAME feature pipeline (adds trailing team/opp/NGS/usage)
    feat = F.build_features_from(panel, teams, ngs, usage,
                                 snaps=snaps,
                                 injuries=F.load_injury_reports(RAW_DIR),
                                 dc=F.load_depth_chart_roles(RAW_DIR))

    # --- keep only the target-week rows of the TARGET SEASON. The prior-season
    #     rows added above (for the bridge) include the prior season's OWN
    #     week-13 rows, which a bare `week == 13` filter would keep and log as
    #     2026 players (2026-12-01: the W13 log picked up 349 spurious
    #     2025-w13 rows, incl. 82 players not on the 2026 roster). The bridge
    #     already consumed them during feature building, so filtering them out
    #     here is a pure log-set fix — the 2026 rows' features are unchanged.
    out = feat.filter((pl.col("week") == week) & (pl.col("season") == season))
    # Live-slate eligibility: drop players who are non-active on the latest
    # weekly roster (IR/RES/CUT/DEV/INA/PUP/NFI/...) or officially Out in the
    # week-W injury report. Runs AFTER build_features_from so injured teammates
    # still feed _attach_vacated for their healthy co-position players.
    out = _filter_ineligible_live(out, season, week)
    return out


def _filter_ineligible_live(out: pl.DataFrame, season: int, week: int) -> pl.DataFrame:
    """Drop players who are non-active on the latest weekly roster or officially
    designated Out on the week-W injury report.

    Applied after ``build_features_from`` so injured players still feed
    ``_attach_vacated`` during feature computation. Only the live scheduled
    panel is affected (the played/replay path is untouched). Players MISSING
    from the roster table are kept (we can't prove they're ineligible).
    """
    if out.height == 0:
        return out

    drop_ids: set[str] = set()

    # 1. Latest weekly roster snapshot at or before `week` (REG only): drop
    #    explicit non-ACT statuses. Keep players with a null status and players
    #    absent from the roster table.
    roster_path = RAW_DIR / "weekly_rosters.parquet"
    if roster_path.exists():
        ros = pl.read_parquet(roster_path)
        if {"season", "week", "gsis_id", "status"} <= set(ros.columns):
            latest = (
                ros.filter((pl.col("season") == season)
                           & (pl.col("week") <= week)
                           & pl.col("gsis_id").is_not_null()
                           & ((pl.col("game_type").is_null())
                              | (pl.col("game_type") == "REG")))
                .sort(["gsis_id", "week"])
                .unique(subset=["gsis_id"], keep="last")
            )
            non_act = latest.filter(pl.col("status").is_not_null()
                                    & (pl.col("status") != "ACT"))
            drop_ids.update(non_act["gsis_id"].to_list())

    # 2. Official week-W injury report: drop players ruled "Out". Keep
    #    Questionable / Doubtful on the board (they may play).
    inj_path = RAW_DIR / "injuries.parquet"
    if inj_path.exists():
        inj = pl.read_parquet(inj_path)
        if {"season", "week", "gsis_id", "report_status"} <= set(inj.columns):
            ruled_out = inj.filter(
                (pl.col("season").cast(pl.Int64) == season)
                & (pl.col("week").cast(pl.Int64) == week)
                & (pl.col("report_status") == "Out")
                & pl.col("gsis_id").is_not_null()
            )
            drop_ids.update(ruled_out["gsis_id"].to_list())

    if not drop_ids:
        return out
    return out.filter(~pl.col("player_id").is_in(sorted(drop_ids)))


def _target_week_fully_played(sched: pl.DataFrame) -> bool:
    """True when EVERY scheduled game of the (season, week) has a final score.

    Used by ``predict_week`` to decide between the two feature sources:
    fully-played weeks have their real feature rows in features.parquet (the
    replay path); unplayed or PARTIALLY-played weeks must use the scheduled
    panel, whose trailing features are strictly prior-week. The old guard
    (`rows.height == 0`) silently kept a partial week's played-game rows and
    skipped the rest of the slate — the W8 Thursday-game edge case.
    """
    if sched.height == 0:
        return False
    finished = sched.filter(pl.col("home_score").is_not_null()
                            & pl.col("away_score").is_not_null())
    return finished.height == sched.height


def predict_week(season: int, week: int) -> list[dict]:
    """Predict every (player, position) row for a (season, week), main model.

    Returns a list of per-player dicts: player_id, player_display_name,
    position, team, preds {stat: value (clipped)}. Rows must exist in
    features.parquet (played weeks) OR be constructable as a scheduled-week
    panel (upcoming weeks, via _build_scheduled_panel).
    """
    payload = _load_payload()
    feat_cols = payload["meta"]["feature_columns"]
    models = payload["models"]

    # Try the existing (played) features first — but ONLY for a fully-played
    # week. For unplayed or partially-played weeks (a Thursday game already in
    # features.parquet while the weekend slate is not), the scheduled panel is
    # the leakage-safe full-slate source.
    feat = _load_features()
    rows = feat.filter((pl.col("season") == season) & (pl.col("week") == week))
    sched_w = pl.read_parquet(RAW_DIR / "schedules.parquet").filter(
        (pl.col("season") == season) & (pl.col("week") == week))
    if rows.height == 0 or not _target_week_fully_played(sched_w):
        # Upcoming week: build a scheduled panel from roster + schedule + the
        # existing trailing features, then select the model's feature columns.
        rows = _build_scheduled_panel(season, week)
        if rows.height == 0:
            raise SystemExit(
                f"no (season={season}, week={week}) rows and could not build a "
                f"scheduled panel (need 2026 roster/schedule data).")
    # Ensure the model's feature columns exist (they should, from the pipeline).
    missing = [c for c in feat_cols if c not in rows.columns]
    if missing:
        raise SystemExit(f"scheduled panel missing model feature cols: {missing}")
    X = rows.select(feat_cols).fill_null(0.0).to_numpy().astype(np.float32)
    dicts = rows.to_dicts()
    # depth-chart role per player (1=starter, 2+=backup) for the room cap.
    role_by_id = {r["player_id"]: r.get("dc_role_rank") for r in dicts
                  if r.get("dc_role_rank") is not None}

    out = []
    for i, r in enumerate(dicts):
        pos = r["position"]
        targets = POS_TARGETS.get(pos, [])
        if not targets:
            continue
        preds = {}
        for t in targets:
            m = models.get(f"{pos}/{t}")
            if m is None:
                continue
            preds[t] = _clip(float(m.predict(X[i:i+1])[0]), t)
        out.append({
            "player_id": r["player_id"],
            "player_display_name": r["player_display_name"],
            "position": pos,
            "team": r.get("team"),
            "preds": preds,
        })
    # Live-path lineup correction: cap each backup below the designated starter
    # in the same (team, position) room (W13 board fix 2026-12-02).
    return _apply_room_cap(out, role_by_id)


# --------------------------------------------------------------------------- #
# LOG (append-only, timestamped)
# --------------------------------------------------------------------------- #
def log_week(season: int, week: int) -> int:
    """Append this week's predictions to the holdout log. Returns n rows."""
    preds = predict_week(season, week)
    if not preds:
        print(f"[holdout] nothing to log for {season} w{week} (no scoring rows).")
        return 0
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    now = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    with LOG_PATH.open("a", encoding="utf-8") as f:
        for p in preds:
            entry = {"season": season, "week": week, "logged_at": now,
                     "player_id": p["player_id"],
                     "player_display_name": p["player_display_name"],
                     "position": p["position"], "team": p["team"],
                     "preds": p["preds"]}
            f.write(json.dumps(entry, default=str) + "\n")
    print(f"[holdout] logged {len(preds)} players for {season} w{week} "
          f"at {now} -> {LOG_PATH}")
    return len(preds)


# --------------------------------------------------------------------------- #
# SCORE (read log + actuals; never writes the log)
# --------------------------------------------------------------------------- #
def _spearman(a, b) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def _stats(pred, actual) -> dict:
    err = np.abs(np.asarray(pred) - np.asarray(actual))
    return {"n": int(len(actual)),
            "mae": round(float(err.mean()), 3),
            "rmse": round(float(np.sqrt((err ** 2).mean())), 3),
            "spearman": round(_spearman(pred, actual), 4)}


def score_week(season: int, week: int) -> dict:
    """Score the logged predictions for a (season, week) against actuals.

    Uses the LATEST logged entry per player (append-only log). Actuals come
    from features.parquet. Also reports the naive baselines (last_game /
    trailing3) on the same rows, computed the same way as src.bench.
    """
    if not LOG_PATH.exists():
        raise SystemExit(f"no holdout log at {LOG_PATH}; run `--log` first.")
    # Load + keep the latest entry per (season, week, player_id).
    entries = {}
    with LOG_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            if e.get("season") != season or e.get("week") != week:
                continue
            key = (e["season"], e["week"], e["player_id"])
            # append-only => later lines are newer; overwrite to keep latest.
            entries[key] = e
    if not entries:
        raise SystemExit(f"no logged entries for {season} w{week}; run `--log` first.")

    feat = _load_features()
    actual = feat.filter((pl.col("season") == season) & (pl.col("week") == week))
    if actual.height == 0:
        raise SystemExit(
            f"no actuals in features.parquet for {season} w{week} yet — "
            f"the games haven't been pulled. Refresh after they're played.")

    # Baselines (last game / trailing3) from features, same as src.bench.
    # Must be computed over the FULL SEASON (shift(1) needs the prior week's
    # row), then keyed by (season, week, player_id) so each scored row matches
    # the right baseline. Keying by player_id alone would let a later week
    # overwrite an earlier one; filtering to one week would null the shift.
    stat_names = sorted({t for ts in POS_TARGETS.values() for t in ts})
    feat_season = (feat.filter(pl.col("season") == season)
                   .sort(["player_id", "season", "week"]))
    for s in stat_names:
        if s in feat_season.columns:
            feat_season = feat_season.with_columns(
                pl.col(s).shift(1).over(["player_id", "season"]).alias(s + "_bg"),
                (pl.col(s).shift(1).over(["player_id", "season"])
                 .rolling_mean(3, min_samples=1).over(["player_id", "season"])
                 .alias(s + "_bg3")))
    # (season, week, player_id) -> row maps.
    def _key(r):
        return (season, int(r["week"]), r["player_id"])
    actual_by = { _key(r): r for r in actual.to_dicts() }
    base_by = { _key(r): r for r in feat_season.to_dicts() }

    per_pos: dict[str, dict[str, list[float]]] = {}
    agg: dict[str, list[float]] = {"model": [], "actual": [],
                                   "last_game": [], "trailing3": []}
    n_scored = 0
    n_zeroed = 0
    for (season_, week_, pid), e in entries.items():
        pos = e["position"]
        targets = POS_TARGETS.get(pos, [])
        if not targets:
            continue
        a = actual_by.get((season_, week_, pid))
        if a is None:
            # 2026-11-19 audit (B5): a logged player with NO actual row was
            # silently dropped here, which biased the score toward players who
            # posted stat lines (by definition above zero). Score them as
            # actual = 0.0 points instead — an active player who posts 0 still
            # costs a lineup slot, and a pre-kickoff Out player we projected is
            # a real miss, not a non-game. (Distinguishing "benched Out" from
            # "active 0" at LOG time is a separate logging-side refinement.)
            a = {}
            n_zeroed += 1

        # --- actual PPR ---
        actual_pts = sum(SCORE.get(s, 0.0) * float(a.get(s) or 0.0) for s in targets)
        # --- logged model PPR ---
        model_pts = sum(SCORE.get(s, 0.0) * float(e["preds"].get(s) or 0.0) for s in targets)
        # --- baselines ---
        b = base_by.get((season_, week_, pid), {})
        last_pts = sum(SCORE.get(s, 0.0) * float(b.get(s + "_bg") or 0.0) for s in targets)
        tr3_pts = sum(SCORE.get(s, 0.0) * float(b.get(s + "_bg3") or 0.0) for s in targets)

        agg["model"].append(model_pts)
        agg["actual"].append(actual_pts)
        agg["last_game"].append(last_pts)
        agg["trailing3"].append(tr3_pts)
        for name, val in (("model", model_pts), ("actual", actual_pts),
                          ("last_game", last_pts), ("trailing3", tr3_pts)):
            per_pos.setdefault(pos, {}).setdefault(name, []).append(val)
        n_scored += 1

    out = {
        "season": season, "week": week, "scoring": SCORING_LABEL,
        "n_logged": len(entries), "n_scored": n_scored,
        "n_zeroed": n_zeroed,
        "logged_at": e.get("logged_at"),
        "note": ("clean holdout: prediction logged pre-kickoff (or replayed "
                 "for an already-played week from the frozen pre-2026 model); "
                 "scored against actuals after the games. Main model only "
                 "(no rookie-prior blend)."),
        "positions": {},
    }
    for pos in POS_TARGETS:
        if pos not in per_pos:
            continue
        d = per_pos[pos]
        out["positions"][pos] = {
            "n": len(d["actual"]),
            "actual_mean_pts": round(float(np.mean(d["actual"])), 2),
            "model": _stats(d["model"], d["actual"]),
            "last_game": _stats(d["last_game"], d["actual"]),
            "trailing3": _stats(d["trailing3"], d["actual"]),
        }
    if n_scored:
        out["aggregate"] = {
            "n": len(agg["actual"]),
            "actual_mean_pts": round(float(np.mean(agg["actual"])), 2),
            "model": _stats(agg["model"], agg["actual"]),
            "last_game": _stats(agg["last_game"], agg["actual"]),
            "trailing3": _stats(agg["trailing3"], agg["actual"]),
        }
    return out


def _print_score(out: dict) -> None:
    print("=" * 72)
    print(f"HOLDOUT SCORE  {out['season']} w{out['week']}  "
          f"({SCORING_LABEL}; model vs baselines, n={out.get('n_scored',0)})")
    print(f"logged_at: {out.get('logged_at')}")
    print("=" * 72)
    hdr = f"{'POS':<4}{'n':>6}{'actμ':>9}   {'MODEL':>22}{'LAST':>22}{'TR3':>22}"
    print(hdr)
    print("-" * 72)
    for pos in POS_TARGETS:
        if pos not in out.get("positions", {}):
            continue
        d = out["positions"][pos]
        def fmt(s):
            return f"{s['mae']:6.2f}/{s['rmse']:<5.1f}/{s['spearman']:+.3f}"
        print(f"{pos:<4}{d['n']:>6}{d['actual_mean_pts']:>9}   "
              f"  {fmt(d['model'])}  {fmt(d['last_game'])}  {fmt(d['trailing3'])}")
    a = out.get("aggregate")
    if a:
        def fmt(s):
            return f"{s['mae']:6.2f}/{s['rmse']:<5.1f}/{s['spearman']:+.3f}"
        print("-" * 72)
        print(f"{'ALL':<4}{a['n']:>6}{a['actual_mean_pts']:>9}   "
              f"  {fmt(a['model'])}  {fmt(a['last_game'])}  {fmt(a['trailing3'])}")
        print("(cols = MAE / RMSE / Spearman; lower MAE/RMSE + higher Spearman is better)")
    print("=" * 72)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--log", action="store_true",
                    help="append this week's predictions to the holdout log "
                         "(run BEFORE kickoff)")
    ap.add_argument("--score", action="store_true",
                    help="score the logged predictions against actuals "
                         "(run AFTER the games)")
    args = ap.parse_args(argv)
    if not args.log and not args.score:
        ap.error("specify --log and/or --score")

    if args.log:
        log_week(args.season, args.week)
    if args.score:
        out = score_week(args.season, args.week)
        _print_score(out)
        # Merge into the score file (one record per season-week).
        SCORE_PATH.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if SCORE_PATH.exists():
            try:
                existing = json.loads(SCORE_PATH.read_text())
            except Exception:
                existing = {}
        if not isinstance(existing, dict) or "weeks" not in existing:
            existing = {"weeks": {}}
        existing["weeks"][f"{args.season}_w{args.week:02d}"] = out
        SCORE_PATH.write_text(json.dumps(existing, indent=2, default=str))
        print(f"-> {SCORE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
