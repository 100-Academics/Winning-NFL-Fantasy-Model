"""Regression: usage-share trailing must be invariant to input row order.

Bug fixed 2026-12-01 (W13 logging): ``_usage_trailing`` computed tr3/s2d with
``.over(player_id, season)`` — which follows PHYSICAL row order — on a table
that had just gone through ``.sort().unique()`` (polars 1.44 ``unique()``
returns hash-ordered rows). The "trailing 3" therefore windowed over 3
arbitrary weeks of the season, and the values differed between two identical
panel builds (verified live: racr_tr3 by up to 17.5, wopr_tr3 by 0.39).
Fix: re-sort on (player_id, season, week) before the trailing — same pattern
as ``_attach_snap_shares`` (audit #3) and ``_ngs_trailing``.

Run:  uv run pytest tests/test_usage_order.py -q
"""
from __future__ import annotations

import polars as pl

from src.features import USAGE_COLS, _usage_trailing

USAGE8 = [f"{c}_{w}" for c in USAGE_COLS for w in ("tr3", "s2d")]


def _usage() -> pl.DataFrame:
    """One player, one season, 5 weeks of DISTINCT values (any wrong window shows)."""
    vals = {"target_share": [0.10, 0.20, 0.30, 0.40, 0.50],
            "air_yards_share": [0.15, 0.25, 0.35, 0.45, 0.55],
            "wopr": [0.50, 0.60, 0.70, 0.80, 0.90],
            "racr": [0.20, 0.22, 0.24, 0.26, 0.28]}
    rows = []
    for week in range(1, 6):
        row = {"season": 2025, "week": week, "player_id": "P1"}
        for c in USAGE_COLS:
            row[c] = vals[c][week - 1]
        rows.append(row)
    return pl.DataFrame(rows)


def _close(a, b) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) < 1e-12


def test_trailing_is_row_order_invariant():
    base = _usage().sort(["player_id", "season", "week"])
    scrambled = base.reverse()  # exactly the opposite physical order
    out_a = _usage_trailing(base).sort(["player_id", "season", "week"])
    out_b = _usage_trailing(scrambled).sort(["player_id", "season", "week"])
    for c in USAGE8:
        a, b = out_a[c].to_list(), out_b[c].to_list()
        assert all(_close(x, y) for x, y in zip(a, b)), \
            f"{c} depends on input row order: {a} vs {b}"


def test_tr3_is_exactly_the_prior_three_weeks():
    out = _usage_trailing(_usage().sort(["player_id", "season", "week"]))
    u = _usage()
    for c in USAGE_COLS:
        v1 = out.filter(pl.col("week") == 1)[c + "_tr3"][0]
        v2 = out.filter(pl.col("week") == 2)[c + "_tr3"][0]
        v3 = out.filter(pl.col("week") == 3)[c + "_tr3"][0]
        v4 = out.filter(pl.col("week") == 4)[c + "_tr3"][0]
        assert v1 is None, f"{c}: week-1 tr3 should be null (no prior games)"
        assert _close(v2, u[c][0]), f"{c}: week-2 tr3 != mean(week 1)"
        assert _close(v3, (u[c][0] + u[c][1]) / 2), f"{c}: week-3 tr3 != mean(weeks 1-2)"
        assert _close(v4, sum(u[c][0:3]) / 3), f"{c}: week-4 tr3 != mean(weeks 1-3)"
