"""Phase 3 — leakage-safe feature engineering.

Everything here is computed from **strictly prior** weeks (never the current
week, never future weeks). The leak-free recipe is:

    x_prior  = value.shift(1) over [key..., season]     # drop the current week
    trailing = x_prior.rolling_mean(window, min_samples=1) over [key..., season]

``.over([..., season])`` also guarantees the window does NOT cross a season
boundary (week 1 of 2025 never looks at 2024). This was validated against
hand-computed values in ``notebooks/explore_phase3.py``.

Feature families (all trailing / prior-week):
  * player_form  — trailing 3/5 of each component stat, plus season-to-date rate
  * usage        — trailing 3/5 of targets, carries, attempts, receptions;
                   season-to-date targets/carries (volume proxy)
  * momentum     — current-week value minus last-week value (week-over-week)
  * team_offense — trailing 3/5 of the player's OWN team total points & yards
  * opp_defense  — trailing 3/5 of the OPPONENT team total points & yards (allowed)
  * nextgen      — trailing 3 of NGS efficiency (comp%, air yds, cushion,
                   separation, yds over expected) — NGS values are post-game,
                   so they are treated as trailing, not same-week inputs

Run:
    uv run python -m src.features        # reads panel, writes features.parquet
"""
from __future__ import annotations

import pathlib

import polars as pl

from src.clean import (
    RELEVANT_POSITIONS,
    PROCESSED_DIR,
    RAW_DIR,
    build_panel,
    load_nextgen,
    load_team_stats,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

KEYS = ["player_id", "season"]  # window is per (player, season), ordered by week

# Component stats that are ALSO meaningful as trailing "form" features.
FORM_STATS = [
    "passing_yards", "passing_tds", "passing_interceptions",
    "rushing_yards", "rushing_tds",
    "receptions", "receiving_yards", "receiving_tds",
    "targets", "carries", "completions", "attempts",
]

WINDOWS = [3, 5]


# --------------------------------------------------------------------------- #
# Rolling helpers (all strictly-prior)
# --------------------------------------------------------------------------- #
def _trailing(key_cols: list[str], col: str, window: int) -> pl.Expr:
    """Last ``window`` games BEFORE the current one, mean (nulls skipped)."""
    return (
        pl.col(col).shift(1).over(key_cols + ["season"])
        .rolling_mean(window, min_samples=1)
        .over(key_cols + ["season"])
    )


def _s2d_rate(key_cols: list[str], col: str) -> pl.Expr:
    """Season-to-date MEAN of prior games for ``col`` (0 if no prior games).

    Uses a wide rolling_mean over the shifted series so week 1 (no prior games)
    yields null -> 0 rather than 0/0 = NaN.
    """
    big = 20  # max regular-season games is 18; 20 covers the whole season
    prior = pl.col(col).shift(1).over(key_cols + ["season"])
    return (
        prior.rolling_mean(big, min_samples=1)
        .over(key_cols + ["season"]).fill_null(0.0)
    )


def _wow(key_cols: list[str], col: str) -> pl.Expr:
    """Week-over-week MOMENTUM, prior-only: last game minus the game before.

    ``value[W-1] - value[W-2]`` — deliberately does NOT use the current week
    ``value[W]`` (that is the target we're trying to predict). A leak-free
    "form momentum" signal.
    """
    return (
        pl.col(col).shift(1).over(key_cols + ["season"])
        - pl.col(col).shift(2).over(key_cols + ["season"])
    )


def _add_trailing(df: pl.DataFrame, key_cols: list[str], cols: list[str]) -> pl.DataFrame:
    exprs: list[pl.Expr] = []
    for c in cols:
        for w in WINDOWS:
            exprs.append(_trailing(key_cols, c, w).alias(f"{c}_tr{w}"))
        exprs.append(_s2d_rate(key_cols, c).alias(f"{c}_s2d"))
    return df.with_columns(exprs)


# --------------------------------------------------------------------------- #
# Player-level features (from the panel's own stats)
# --------------------------------------------------------------------------- #
def _player_features(panel: pl.DataFrame) -> pl.DataFrame:
    # CRITICAL: Polars `.over()` windows follow physical row order within each
    # group, so the frame MUST be week-sorted inside each (player, season)
    # before any shift/rolling — otherwise "trailing" is not actually prior.
    p = panel.sort(KEYS + ["week"])
    p = _add_trailing(p, KEYS, FORM_STATS)
    # usage volume season-to-date (distinct from form)
    for c in ["targets", "carries"]:
        big = 20
        prior = pl.col(c).shift(1).over(KEYS + ["season"])
        p = p.with_columns(
            prior.fill_null(0.0).rolling_sum(big, min_samples=1)
            .over(KEYS + ["season"]).fill_null(0.0).alias(f"{c}_s2d_total")
        )
    # week-over-week momentum on the headline stats
    for c in ["passing_yards", "rushing_yards", "receiving_yards",
              "receptions", "targets", "carries"]:
        p = p.with_columns(_wow(KEYS, c).alias(f"{c}_wow"))
    # games played so far this season (recency / availability signal)
    big = 20
    p = p.with_columns(
        pl.col("week").is_not_null()
        .shift(1).over(KEYS + ["season"])
        .rolling_sum(big, min_samples=1).over(KEYS + ["season"])
        .cast(pl.Float64).fill_null(0.0).alias("games_played_s2d")
    )
    return p


# --------------------------------------------------------------------------- #
# Team-offense & opponent-defense (from team stats, trailing)
# --------------------------------------------------------------------------- #
def _team_totals(team: pl.DataFrame) -> pl.DataFrame:
    """Trailing (prior-week) strength of a team's OFFENSE.

    Uses total yards (passing + rushing + receiving) rather than a derived
    points total — the team-stat TD columns also count opponent scoring, so a
    clean score formula isn't reliable, and yards are a more robust "allowed"
    proxy. All values are trailing (strictly prior weeks) within the season.
    """
    t = team.select(["season", "week", "team",
                     "passing_yards", "rushing_yards", "receiving_yards"])
    t = t.with_columns(
        (pl.col("passing_yards") + pl.col("rushing_yards") + pl.col("receiving_yards"))
        .cast(pl.Float64).fill_null(0.0).alias("total_yards")
    )
    t = t.sort(["team", "season", "week"])  # window order must be week-sorted
    t = _add_trailing(t, ["team", "season"], ["total_yards"])
    keep = ["season", "week", "team"]
    for w in WINDOWS:
        keep.append(f"total_yards_tr{w}")
    keep.append("total_yards_s2d")
    return t.select(keep).unique(subset=["season", "week", "team"])


def _attach_team_and_opp(panel: pl.DataFrame, team: pl.DataFrame) -> pl.DataFrame:
    tt = _team_totals(team)
    # own team offense
    own = tt.rename({"team": "team"}).select(
        ["season", "week", "team"] + [c for c in tt.columns if c not in ("season", "week", "team")]
    )
    out = panel.join(own, on=["season", "week", "team"], how="left", suffix="_team")
    # opponent defense (same trailing stats, but the opponent's team)
    opp = tt.rename({"team": "opponent_team"}).select(
        ["season", "week", "opponent_team"] + [c for c in tt.columns if c not in ("season", "week", "team")]
    )
    out = out.join(opp, on=["season", "week", "opponent_team"], how="left", suffix="_opp")
    return out


# --------------------------------------------------------------------------- #
# NextGen efficiency (trailing; NGS values are post-game outcomes)
# --------------------------------------------------------------------------- #
def _ngs_trailing(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    keys = ["player_display_name", "season"]
    df = df.sort(keys + ["week"])  # window order must be week-sorted
    out = df.with_columns(
        [_trailing(keys, c, 3).alias(f"ngs_{c}_tr3") for c in cols]
    )
    return out.select(
        ["season", "week", "player_display_name"] + [f"ngs_{c}_tr3" for c in cols]
    ).unique(subset=["season", "week", "player_display_name"])


def _attach_nextgen(panel: pl.DataFrame, ngs: dict[str, pl.DataFrame]) -> pl.DataFrame:
    out = panel
    # passing (QB)
    if ngs["passing"].height:
        cols = ["completion_percentage", "avg_time_to_throw", "aggressiveness",
                "avg_completed_air_yards"]
        g = ngs["passing"].select(
            ["season", "week", "player_display_name"] +
            [c for c in cols if c in ngs["passing"].columns]
        )
        g = _ngs_trailing(g, [c for c in cols if c in g.columns])
        out = out.join(g, on=["season", "week", "player_display_name"], how="left")
    # receiving (WR/TE)
    if ngs["receiving"].height:
        cols = ["avg_cushion", "avg_separation", "percent_share_of_intended_air_yards",
                "catch_percentage"]
        g = ngs["receiving"].select(
            ["season", "week", "player_display_name"] +
            [c for c in cols if c in ngs["receiving"].columns]
        )
        g = _ngs_trailing(g, [c for c in cols if c in g.columns])
        out = out.join(g, on=["season", "week", "player_display_name"], how="left")
    # rushing (RB)
    if ngs["rushing"].height:
        cols = ["efficiency", "rush_yards_over_expected_per_att", "avg_time_to_los"]
        g = ngs["rushing"].select(
            ["season", "week", "player_display_name"] +
            [c for c in cols if c in ngs["rushing"].columns]
        )
        g = _ngs_trailing(g, [c for c in cols if c in g.columns])
        out = out.join(g, on=["season", "week", "player_display_name"], how="left")
    return out


# --------------------------------------------------------------------------- #
# Usage shares + prior-season bridge (2026-10-22 A/B winners)
# --------------------------------------------------------------------------- #
USAGE_COLS = ["target_share", "air_yards_share", "wopr", "racr"]
PREV_SEASON_STATS = ["targets", "carries", "attempts", "receptions",
                     "receiving_yards", "passing_yards"]


def load_usage(raw_dir: pathlib.Path = RAW_DIR) -> pl.DataFrame:
    """Per-game usage/efficiency shares from the raw player table (REG only)."""
    return (pl.read_parquet(raw_dir / "player_weekly_stats.parquet")
            .filter(pl.col("season_type") == "REG")
            .select(["season", "week", "player_id", *USAGE_COLS])
            .sort(["player_id", "season", "week"])
            .unique(subset=["season", "week", "player_id"]))


def _usage_trailing(usage: pl.DataFrame) -> pl.DataFrame:
    # WINDOW ORDER MUST BE WEEK-SORTED within (player, season): polars `.over()`
    # follows PHYSICAL row order, and load_usage ends with `.sort(...).unique(subset=...)`
    # — in polars 1.44 `unique()` SCRAMBLES the sort (rows come back hash-ordered).
    # Without this re-sort the "trailing" tr3/s2d window over arbitrary rows of the
    # season, not the prior weeks, and the values are non-deterministic between
    # identical builds (verified 2026-12-01: two identical panel calls differed in
    # racr_tr3 by up to 17.5). Same fix as _attach_snap_shares / _ngs_trailing.
    out = usage.sort(["player_id", "season", "week"])
    for c in USAGE_COLS:
        out = out.with_columns([
            _trailing(["player_id"], c, 3).alias(f"{c}_tr3"),
            _s2d_rate(["player_id"], c).alias(f"{c}_s2d"),
        ])
    return out.select(
        ["season", "week", "player_id"] +
        [f"{c}_{w}" for c in USAGE_COLS for w in ("tr3", "s2d")]
    )


def _attach_usage_shares(feat: pl.DataFrame,
                         usage: pl.DataFrame | None) -> pl.DataFrame:
    """Trailing usage/efficiency shares (target share, air yards, WoPR, RaCR).

    2026-10-22 A/B (notebooks/_exp_feedback_ab.py, V2/V6 vs V0 on the clean
    2025 holdout): adding these lifted pooled Spearman 0.496 -> 0.513,
    early-season rho 0.498 -> 0.534, and beat-baseline 9/16 -> 12/16. Trailing
    box totals alone cannot separate a real usage role from a low-snap
    efficiency fluke (the Week-4 Parker Washington over-projection is this
    failure mode); the shares can. Strictly trailing: shift(1) within
    (player_id), week-sorted, so the current week's outcome never leaks in.
    """
    if usage is None or not usage.height:
        cols = [f"{c}_{w}" for c in USAGE_COLS for w in ("tr3", "s2d")]
        return feat.with_columns([pl.lit(None, dtype=pl.Float64).alias(c)
                                  for c in cols])
    return feat.join(_usage_trailing(usage),
                     on=["season", "week", "player_id"], how="left")


# --------------------------------------------------------------------------- #
# Snap share + vacated opportunity (audit A/B 2026-11-17, notebooks/_exp_audit_ab.py)
# --------------------------------------------------------------------------- #
SNAP_FEATURES = ["snap_pct_tr3", "snap_pct_s2d"]
VAC_FEATURES = ["vac_targets_tr3", "vac_carries_tr3", "n_vacated"]
# Depth-chart role rank (W13 board fix A/B 2026-12-02, notebooks/_ab_w13_fixes.py):
# 1 = designated starter, 2 = backup, 3+ = depth, within (season, week, team, pos).
DC_FEATURES = ["dc_role_rank"]


def load_snap_counts(raw_dir: pathlib.Path = RAW_DIR) -> pl.DataFrame:
    """Per-game offensive snap share (NGS ``offense_pct``), REG, by display name."""
    try:
        df = pl.read_parquet(raw_dir / "snap_counts.parquet")
    except FileNotFoundError:
        return pl.DataFrame()
    return (df.filter((pl.col("game_type") == "REG")
                      & pl.col("position").is_in(["QB", "RB", "WR", "TE"]))
            .select(["season", "week", "player", "offense_pct"])
            .rename({"player": "player_display_name"})
            .cast({"season": pl.Int32, "week": pl.Int32})
            .sort(["player_display_name", "season", "week"])
            .unique(subset=["season", "week", "player_display_name"]))


def load_injury_reports(raw_dir: pathlib.Path = RAW_DIR) -> pl.DataFrame:
    """Official pre-game Out/Doubtful designations, one row per
    (season, week, team, position, player)."""
    try:
        df = pl.read_parquet(raw_dir / "injuries.parquet")
    except FileNotFoundError:
        return pl.DataFrame()
    return (df.filter(pl.col("report_status").is_in(["Out", "Doubtful"]))
            .select(["season", "week", "team", "position", "gsis_id"])
            .cast({"season": pl.Int32, "week": pl.Int32})
            .unique())


def load_depth_chart_roles(raw_dir: pathlib.Path = RAW_DIR) -> pl.DataFrame:
    """Per-(season, week, team, player) depth-chart role rank for QB/RB/WR/TE.

    ``dc_role_rank`` is the player's rank within their position group
    (1 = designated starter, 2 = backup, 3+ = depth), taken from the official
    NFL depth chart in effect at the start of that week.

    Two source schemas are normalized into one (season, week, team, player_id,
    dc_role_rank) frame:
      * 2016-2024: per-week rows (``depth_team`` = rank) — used directly.
      * 2025-2026: daily timestamped snapshots (``dt`` + ``pos_rank``); each is
        mapped to the (season, week) whose first REG gameday is at or after the
        snapshot (backward asof on date, per team/player/position).

    A player listed under multiple position groups keeps their BEST (min) rank.
    Returns an empty frame if the file is absent (feature -> null -> read as 0).
    """
    try:
        dc = pl.read_parquet(raw_dir / "depth_charts.parquet")
    except FileNotFoundError:
        return pl.DataFrame()
    sched = pl.read_parquet(raw_dir / "schedules.parquet")
    SKILL = ["QB", "RB", "WR", "TE"]
    pmap = {"Quarterback": "QB", "Running Back": "RB",
            "Wide Receiver": "WR", "Tight End": "TE"}

    frames: list[pl.DataFrame] = []

    # --- legacy per-week schema (2016-2024) ---
    if "week" in dc.columns and "depth_team" in dc.columns:
        leg = dc.filter(pl.col("week").is_not_null()
                        & pl.col("position").is_in(SKILL)
                        & pl.col("gsis_id").is_not_null()
                        & ((pl.col("game_type").is_null())
                           | (pl.col("game_type") == "REG")))
        if leg.height:
            frames.append(leg.select(["season", "week", "club_code",
                                      "gsis_id", "depth_team"])
                          .with_columns(pl.col("depth_team").cast(pl.Int32))
                          .rename({"club_code": "team", "gsis_id": "player_id"})
                          .select(["season", "week", "team", "player_id",
                                   pl.col("depth_team").alias("dc_role_rank")]))

    # --- timestamped snapshot schema (2025-2026) ---
    if "dt" in dc.columns and "pos_rank" in dc.columns:
        wd = (sched.filter(pl.col("game_type") == "REG")
              .select(["season", "week", "gameday"])
              .group_by(["season", "week"], maintain_order=True)
              .agg(pl.col("gameday").min().alias("first_day")))
        new = dc.filter(pl.col("dt").is_not_null()
                        & pl.col("pos_name").is_in(list(pmap)))
        if new.height:
            new = (new.with_columns(pl.col("pos_name").replace(pmap).alias("pos"))
                   .select(["dt", "team", "gsis_id", "pos", "pos_rank"])
                   .rename({"gsis_id": "player_id"})
                   .with_columns(pl.col("dt").str.slice(0, 10)
                                 .str.to_date().alias("tdate"))
                   .drop("dt")
                   .sort(["team", "player_id", "pos", "tdate"]))
            players = new.select(["team", "player_id", "pos"]).unique()
            targets = (wd.select(["season", "week"])
                       .join(players, how="cross")
                       .join(wd.select(["season", "week", "first_day"]),
                             on=["season", "week"], how="left")
                       .with_columns(pl.col("first_day").str.to_date()
                                     .alias("tdate"))
                       .drop("first_day"))
            joined = targets.join_asof(new, on="tdate",
                                       by=["team", "player_id", "pos"],
                                       strategy="backward")
            frames.append(joined.filter(pl.col("pos_rank").is_not_null())
                          .select(["season", "week", "team", "player_id",
                                  "pos_rank"])
                          .rename({"pos_rank": "dc_role_rank"}))

    if not frames:
        return pl.DataFrame()
    all_dc = pl.concat(frames, how="diagonal_relaxed")
    return (all_dc.group_by(["season", "week", "team", "player_id"],
                            maintain_order=True)
            .agg(pl.col("dc_role_rank").min().alias("dc_role_rank")))


def _attach_snap_shares(feat: pl.DataFrame,
                        snaps: pl.DataFrame | None) -> pl.DataFrame:
    """Trailing share of offensive snaps (``offense_pct`` tr3/s2d).

    2026-11-17 audit A/B (notebooks/_exp_audit_ab.py, clean 2025 holdout):
    V1 alone pooled rho 0.5633 -> 0.5658, MAE 3.885 -> 3.882; combined with
    vacated opportunity (V3) pooled rho 0.5674, MAE 3.868, and no stat
    regressed by more than 0.001. Distinguishes a cold-streak 75%-snap
    starter from a 15%-snap backup who caught one long TD — the
    bottom-decile over-prediction failure mode in NOTES.md. Strictly
    trailing: shift(1) within (player, season).
    """
    if snaps is None or not snaps.height:
        return feat.with_columns([pl.lit(None, dtype=pl.Float64).alias(c)
                                  for c in SNAP_FEATURES])
    # WINDOW ORDER MUST BE WEEK-SORTED within (player, season): polars `.over()`
    # follows PHYSICAL row order, and load_snap_counts ends with
    # `.sort(...).unique(subset=...)` — in polars 1.44 `unique()` SCRAMBLES the
    # sort (verified: rows come back hash-ordered, e.g. a veteran's weeks appear
    # as (2021,14),(2018,4),(2018,16)...). Without this re-sort the "trailing"
    # tr3/s2d window over arbitrary rows, not the prior weeks. Same fix as
    # _ngs_trailing, which sorts before its trailing for exactly this reason.
    snaps = snaps.sort(["player_display_name", "season", "week"])
    g = snaps.with_columns([
        _trailing(["player_display_name"], "offense_pct", 3).alias("snap_pct_tr3"),
        _s2d_rate(["player_display_name"], "offense_pct").alias("snap_pct_s2d"),
    ]).select(["season", "week", "player_display_name", *SNAP_FEATURES])
    return feat.join(g, on=["season", "week", "player_display_name"], how="left")


def _attach_vacated(feat: pl.DataFrame,
                    injuries: pl.DataFrame | None) -> pl.DataFrame:
    """Pre-kickoff "vacated opportunity": trailing volume of the player's
    same-position teammates designated Out/Doubtful in the official week-W
    injury report (team-level targets/carries + count).

    2026-11-17 audit A/B (V2/V3, clean 2025 holdout): V2 alone pooled rho
    +0.0011; with snap share (V3) +0.0041 pooled and +0.0028 early-season,
    14/16 stats non-negative. Elevates next-man-up starters the week after
    RB1/WR1 is ruled out, instead of waiting 1-3 weeks of box scores.
    No leakage: ``report_status[W]`` is the pre-game designation, and the
    volume is the teammate's LAST AVAILABLE trailing value (backward asof
    at or before week W — injured players often have no stats row in W).
    """
    if injuries is None or not injuries.height:
        return feat.with_columns([pl.lit(None, dtype=pl.Float64).alias(c)
                                  for c in VAC_FEATURES])
    vol = (feat.select(["season", "week", "player_id",
                        "targets_tr3", "carries_tr3"])
           .unique().sort(["player_id", "season", "week"])
           .with_columns(pl.col(["targets_tr3", "carries_tr3"])
                         .cast(pl.Float64).fill_null(0.0)))
    j = (injuries.rename({"gsis_id": "player_id"})
         .sort(["player_id", "season", "week"])
         .join_asof(vol, on="week", by=["player_id", "season"],
                    strategy="backward"))
    jv = j.filter(pl.col("targets_tr3").is_not_null())
    # Team-level vacated volume (the raw sum, including every listed player).
    vac = (jv
           .group_by(["season", "week", "team", "position"], maintain_order=True)
           .agg([pl.col("targets_tr3").sum().alias("vac_targets_tr3"),
                 pl.col("carries_tr3").sum().alias("vac_carries_tr3"),
                 pl.len().cast(pl.Int64).alias("n_vacated")]))
    # SELF-EXCLUSION: an Out/Doubtful player's own trailing volume must not be
    # counted in their OWN row. On the live scheduled panel the injured player
    # stays in ``feat`` (dummy row) and would otherwise boost themselves; on
    # Doubtful-who-played training rows the same double-count happens. Subtract
    # the player's own contribution from their own (season, week, team, pos) row.
    self_vac = (jv
                .select(["season", "week", "team", "position", "player_id",
                        pl.col("targets_tr3").alias("_st"),
                        pl.col("carries_tr3").alias("_sc"),
                        pl.lit(1, dtype=pl.Int64).alias("_sn")])
                .unique(subset=["season", "week", "team", "position", "player_id"]))
    out = (feat
           .join(vac, on=["season", "week", "team", "position"], how="left")
           .join(self_vac, on=["season", "week", "team", "position", "player_id"],
                 how="left"))
    rem_n = pl.col("n_vacated") - pl.col("_sn").fill_null(0)
    return (out.with_columns([
        pl.when(rem_n > 0)
          .then((pl.col("vac_targets_tr3") - pl.col("_st").fill_null(0.0))
                .clip(lower_bound=0.0)).otherwise(None).alias("vac_targets_tr3"),
        pl.when(rem_n > 0)
          .then((pl.col("vac_carries_tr3") - pl.col("_sc").fill_null(0.0))
                .clip(lower_bound=0.0)).otherwise(None).alias("vac_carries_tr3"),
        pl.when(rem_n > 0).then(rem_n).otherwise(None).alias("n_vacated"),
    ]).drop(["_st", "_sc", "_sn"]))


def _attach_depth_roles(feat: pl.DataFrame,
                        dc: pl.DataFrame | None) -> pl.DataFrame:
    """Depth-chart role rank (1=starter, 2=backup, 3+=depth) per
    (season, week, team, player). W13 board fix A/B 2026-12-02
    (notebooks/_ab_w13_fixes.py, V2 arm): non-negative on the clean 2025
    holdout (pooled MAE 8.067 -> 8.026, early-season rho +0.0046) and the
    direct signal that separates a designated starter from a backup in the
    same position room (QB1 vs QB2, RB1 vs RB2). Strictly prior information:
    the chart in effect at the start of the week. Omitted/absent -> null
    (read as 0 by the models)."""
    if dc is None or not dc.height:
        return feat.with_columns([pl.lit(None, dtype=pl.Float64)
                                  .alias(c) for c in DC_FEATURES])
    return feat.join(dc, on=["season", "week", "team", "player_id"], how="left")


def per_session_shift(per_season: pl.DataFrame) -> pl.DataFrame:
    """Tag season-S aggregates as the PRIOR-season features of season S+1,
    keeping every aggregate column (regression: an earlier version's select
    kept only the keys and dropped them all)."""
    return per_season.with_columns(
        (pl.col("season") + 1).cast(pl.Int32).alias("_season_next")) \
        .drop("season").rename({"_season_next": "season"})


def _prev_season_bridge(feat: pl.DataFrame, panel: pl.DataFrame) -> pl.DataFrame:
    """Prior-season per-game stats: the veteran bridge into Week 1-3.

    Every within-season rolling window partitions by (player_id, season) and
    starts null (read as 0), so a veteran enters Week 1 with zero form
    features while rookies get the rookie prior. A player's season-S stats are
    tagged as the PRIOR-season features for season S+1 and joined in — strictly
    the previous season, so no leakage. 2026-10-22 A/B (V3/V6): pooled rho
    0.496 -> 0.506 alone; combined with the usage shares (V6) it is the best
    arm: pooled 0.513, early-season 0.534. Trees learn how fast prior-season
    usage should decay into the current season (role changes included).
    """
    p = panel.select(["player_id", "season", "week", *PREV_SEASON_STATS])
    per_season = (p.group_by(["player_id", "season"])
                  .agg([pl.col(s).mean().alias(f"prev_season_{s}_pg")
                        for s in PREV_SEASON_STATS]
                       + [pl.len().alias("prev_season_games")]))
    # Regression 2026-11-17: the original select here kept ONLY (player_id,
    # season), silently dropping every bridge column — the "prior-season
    # bridge" documented in NOTES.md was never actually in the model.
    per_season = per_session_shift(per_season)
    return feat.join(per_season, on=["player_id", "season"], how="left")


# --------------------------------------------------------------------------- #
# Top-level
# --------------------------------------------------------------------------- #
def build_features_from(panel: pl.DataFrame, team: pl.DataFrame,
                        ngs: dict[str, pl.DataFrame],
                        usage: pl.DataFrame | None = None,
                        snaps: pl.DataFrame | None = None,
                        injuries: pl.DataFrame | None = None,
                        dc: pl.DataFrame | None = None) -> pl.DataFrame:
    """Build leakage-safe features from pre-loaded inputs.

    Split out from :func:`build_features` so tests can perturb ``panel`` and
    rebuild without re-reading every raw file. ``usage`` is the REG
    player_weekly_stats usage-share table (see :func:`load_usage`); the live
    scheduled-panel path passes a dummy-row-augmented copy. ``snaps`` is the
    NGS snap-share table (:func:`load_snap_counts`); ``injuries`` is the
    Out/Doubtful designations (:func:`load_injury_reports`); ``dc`` is the
    depth-chart role table (:func:`load_depth_chart_roles`). Omitted tables
    yield null feature columns (read as 0 by the models).
    """
    # Keep the scoring positions we model (QB/RB/WR/TE/K).
    feat = panel.filter(pl.col("position").is_in(sorted(RELEVANT_POSITIONS)))
    feat = _player_features(feat)
    feat = _attach_team_and_opp(feat, team)
    feat = _attach_nextgen(feat, ngs)
    feat = _attach_usage_shares(feat, usage)
    feat = _attach_snap_shares(feat, snaps)
    feat = _attach_vacated(feat, injuries)
    feat = _attach_depth_roles(feat, dc)
    feat = _prev_season_bridge(feat, panel)
    return feat


def build_features(raw_dir: pathlib.Path = RAW_DIR) -> pl.DataFrame:
    panel = build_panel(raw_dir)
    team = load_team_stats(raw_dir)
    ngs = load_nextgen(raw_dir)
    usage = load_usage(raw_dir)
    snaps = load_snap_counts(raw_dir)
    injuries = load_injury_reports(raw_dir)
    dc = load_depth_chart_roles(raw_dir)
    return build_features_from(panel, team, ngs, usage,
                               snaps=snaps, injuries=injuries, dc=dc)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    feat = build_features()
    out = PROCESSED_DIR / "features.parquet"
    feat.write_parquet(out)
    n_features = feat.width - (
        # keys + targets + context are not "model features"; count them roughly
        9  # player_id, display_name, season, week, team, opp, game_id, position, position_group
    )
    print(f"features: {feat.height:,} rows x {feat.width} cols -> {out}")
    print(f"scoring positions: {feat['position'].unique().to_list()}")
    print(f"approx model-feature count: {n_features}")
    # show a few feature null-rates to confirm trailing worked
    sample = ["passing_yards_tr3", "passing_yards_s2d", "total_points_tr3_team",
              "total_points_tr3_opp", "targets_s2d_total"]
    sample = [c for c in sample if c in feat.columns]
    for c in sample:
        print(f"  {c:<22} nulls={feat[c].is_null().sum():>7} of {feat.height}")


if __name__ == "__main__":
    main()
