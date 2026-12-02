"""W13 board-fix regression tests (2026-12-02).

Two correctness fixes, each with an exact hand-computed expectation:

1. ``_attach_vacated`` self-exclusion — a player's OWN trailing volume must not
   be counted in their OWN vacated-opportunity row (it used to self-boost on
   the live scheduled panel where the injured player stays in the feature
   frame). Verified by hand on a 2-player same-room synthetic panel.

2. ``_filter_ineligible_live`` — the live scheduled panel drops players who are
   non-ACTIVE on the latest weekly roster (IR/RES/CUT/DEV/INA/...) or officially
   Out in the week-W injury report, while KEEPING players absent from the
   roster table (we can't prove they're ineligible). Verified against a
   synthetic roster + injury report in a temp dir.

Run:
    uv run pytest tests/test_w13_fixes.py -q
"""
from __future__ import annotations

import pathlib

import polars as pl
import pytest

from src import features as F
from src.features import build_features_from


# --------------------------------------------------------------------------- #
# 1. vac self-exclusion
# --------------------------------------------------------------------------- #
def _panel_2qb() -> pl.DataFrame:
    """Two QBs (P1, P2) on team A, 2024 weeks 1-3, deterministic targets."""
    rows = []
    for week in (1, 2, 3):
        for pid, name, t in (("P1", "Alpha One", [10.0, 20.0, 30.0]),
                             ("P2", "Beta Two", [100.0, 200.0, 300.0])):
            rows.append({
                "player_id": pid,
                "player_display_name": name,
                "season": 2024,
                "week": week,
                "team": "A",
                "opponent_team": "B",
                "game_id": f"2024_{week:02d}_AB",
                "position": "QB",
                "position_group": "QB",
                "passing_yards": float(200 + 10 * week),
                "passing_tds": float(1.0),
                "passing_interceptions": 0.0,
                "passing_air_yards": 100.0,
                "rushing_yards": 0.0, "rushing_tds": 0.0, "rushing_fumbles": 0.0,
                "receptions": 0.0, "receiving_yards": 0.0,
                "receiving_tds": 0.0, "receiving_fumbles": 0.0,
                "targets": float(t[week - 1]),
                "carries": 0.0, "completions": 20.0, "attempts": 30.0,
                "home_flag": 1, "signed_spread": -3.0, "total_line": 44.0,
                "player_implied_total": 23.5, "rest_days_player": 7,
                "rest_days_opp": 7, "rest_diff": 0, "temp": 60.0, "wind": 8.0,
                "roof_indoor": 0,
            })
    return pl.DataFrame(rows)


def _empty_team() -> pl.DataFrame:
    return pl.DataFrame({
        "season": pl.Series([], dtype=pl.Int32),
        "week": pl.Series([], dtype=pl.Int32),
        "team": pl.Series([], dtype=pl.String),
        "passing_yards": pl.Series([], dtype=pl.Int32),
        "rushing_yards": pl.Series([], dtype=pl.Int32),
        "receiving_yards": pl.Series([], dtype=pl.Int32),
    })


def _empty_ngs() -> dict[str, pl.DataFrame]:
    empty = pl.DataFrame({
        "season": pl.Series([], dtype=pl.Int32),
        "week": pl.Series([], dtype=pl.Int32),
        "player_display_name": pl.Series([], dtype=pl.String),
    })
    return {"passing": empty, "receiving": empty, "rushing": empty}


def test_vacated_opportunity_excludes_self():
    """Both QBs on team A are Out at week 3. Each player's vacated volume must
    be ONLY the other player's trailing targets — never their own."""
    panel = _panel_2qb()
    injuries = pl.DataFrame({
        "season": [2024, 2024],
        "week": [3, 3],
        "team": ["A", "A"],
        "position": ["QB", "QB"],
        "gsis_id": ["P1", "P2"],
        "report_status": ["Out", "Out"],
    })
    feat = build_features_from(panel, _empty_team(), _empty_ngs(),
                               injuries=injuries)

    # Hand-computed trailing-3 targets at week 3 (mean of weeks 1-2):
    #   P1: (10+20)/2 = 15      P2: (100+200)/2 = 150
    w3 = feat.filter((pl.col("season") == 2024) & (pl.col("week") == 3))
    p1 = w3.filter(pl.col("player_id") == "P1")
    p2 = w3.filter(pl.col("player_id") == "P2")

    assert p1["vac_targets_tr3"][0] == pytest.approx(150.0), (
        "P1's vac must be ONLY P2's volume (150), not include P1's own 15")
    assert p1["n_vacated"][0] == 1, "P1 sees 1 other vacated QB, not 2"
    assert p2["vac_targets_tr3"][0] == pytest.approx(15.0), (
        "P2's vac must be ONLY P1's volume (15), not include P2's own 150")
    assert p2["n_vacated"][0] == 1, "P2 sees 1 other vacated QB, not 2"


def test_vacated_opportunity_none_when_no_injury():
    """No injuries -> every vac feature is null (read as 0 by the models)."""
    panel = _panel_2qb()
    feat = build_features_from(panel, _empty_team(), _empty_ngs(),
                               injuries=None)
    w3 = feat.filter((pl.col("season") == 2024) & (pl.col("week") == 3))
    assert w3["vac_targets_tr3"].is_null().all()
    assert w3["n_vacated"].is_null().all()


# --------------------------------------------------------------------------- #
# 2. live-slate eligibility filter
# --------------------------------------------------------------------------- #
def test_filter_ineligible_live(monkeypatch, tmp_path: pathlib.Path):
    """Drop non-ACT roster players + week-W Out injuries; keep roster-absent."""
    import src.holdout as H

    # Synthetic latest roster (week <= 13): P_ACT active, P_IR on IR, P_CUT cut.
    roster = pl.DataFrame({
        "season": [2026, 2026, 2026],
        "week": [12, 12, 12],
        "team": ["SEA", "SEA", "SEA"],
        "gsis_id": ["P_ACT", "P_IR", "P_CUT"],
        "status": ["ACT", "IR", "CUT"],
        "game_type": ["REG", "REG", "REG"],
    })
    # Week-13 injury report: P_OUT ruled Out (also active on roster -> double).
    injuries = pl.DataFrame({
        "season": [2026, 2026],
        "week": [13, 13],
        "team": ["MIN", "MIN"],
        "gsis_id": ["P_OUT", "P_Q"],
        "report_status": ["Out", "Questionable"],
    })
    roster.write_parquet(tmp_path / "weekly_rosters.parquet")
    injuries.write_parquet(tmp_path / "injuries.parquet")
    monkeypatch.setattr(H, "RAW_DIR", tmp_path)

    # The live panel's target-week rows (player_id is what the filter keys on).
    out = pl.DataFrame({
        "player_id": ["P_ACT", "P_IR", "P_CUT", "P_OUT", "P_Q", "P_ABS"],
        "player_display_name": ["a", "b", "c", "d", "e", "f"],
        "position": ["QB", "QB", "RB", "QB", "RB", "WR"],
        "team": ["SEA", "SEA", "SEA", "MIN", "MIN", "SF"],
        "season": [2026] * 6,
        "week": [13] * 6,
    })
    kept = H._filter_ineligible_live(out, 2026, 13)
    kept_ids = set(kept["player_id"].to_list())

    assert "P_ACT" in kept_ids, "active roster player is kept"
    assert "P_Q" in kept_ids, "Questionable is kept (may play)"
    assert "P_ABS" in kept_ids, "roster-absent player is kept (can't prove out)"
    assert "P_IR" not in kept_ids, "IR player is dropped"
    assert "P_CUT" not in kept_ids, "cut player is dropped"
    assert "P_OUT" not in kept_ids, "week-W Out player is dropped"


# --------------------------------------------------------------------------- #
# 3. room cap (backup capped below the designated starter in the same room)
# --------------------------------------------------------------------------- #
def test_room_cap_limits_backup_below_starter():
    """In a QB room, the backup's points are capped at BACKUP_ROOM_CAP x the
    starter's; the starter is untouched. A room with no starter is uncapped."""
    import src.holdout as H

    def mk(pid, role, py, pt, pi, ry):
        return {"player_id": pid, "player_display_name": pid, "position": "QB",
                "team": "A", "preds": {"passing_yards": float(py),
                                       "passing_tds": float(pt),
                                       "passing_interceptions": float(pi),
                                       "rushing_yards": float(ry),
                                       "rushing_tds": 0.0}}

    starter = mk("S1", 1, 400, 3, 1, 10)   # 16 + 12 - 2 + 1 = 27.0 pts
    backup = mk("B1", 2, 390, 3, 1, 10)    # 15.6 + 12 - 2 + 1 = 26.6 pts
    lone = mk("L1", 2, 300, 2, 1, 10)      # backup in a room with NO starter
    lone["team"] = "B"                      # different room -> no starter there

    out = [starter, backup, lone]
    role_by_id = {"S1": 1, "B1": 2, "L1": 2}
    H._apply_room_cap(out, role_by_id)

    s_pts = H._pts_from_preds(starter["preds"])
    b_pts = H._pts_from_preds(backup["preds"])
    l_pts = H._pts_from_preds(lone["preds"])

    assert s_pts == pytest.approx(27.0), "starter is untouched"
    assert b_pts == pytest.approx(H.BACKUP_ROOM_CAP * 27.0), (
        "backup capped at BACKUP_ROOM_CAP x starter (13.5), not its raw 26.6")
    assert b_pts < s_pts, "backup now ranks below the starter in the room"
    assert l_pts == pytest.approx(0.04 * 300 + 8 - 2 + 1.0), (
        "backup in a starter-less room is uncapped (de facto starter)")
