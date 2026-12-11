"""2026 w14 board data (ESPN STANDARD non-PPR) from the LATEST logged entry.

Offense: top-10 per position (start/sit board), converted from the raw
stat components in models/holdout_log.jsonl to ESPN-standard points.
  passing    0.04 / yd,  4 / TD,  -2 / INT
  rushing    0.10 / yd,  6 / TD
  receiving  0.10 / yd,  6 / TD        (NO point per reception)

Defense: the full D/ST board (all teams) from models/holdout_log_def.jsonl,
  board order = rank by opponent's Vegas implied total, lowest first.

Writes models/w14_board.json for the board widget.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from src.scoring import ESPN_STANDARD as ESPN

REPO = Path(__file__).resolve().parent.parent
POS = ["QB", "RB", "WR", "TE"]


def pts(preds: dict) -> float:
    return round(sum(ESPN.get(k, 0.0) * v for k, v in preds.items()), 2)


def main() -> None:
    # ---- offense (latest entry per (season, week, player_id)) ----
    entries: dict[tuple[int, int, str], dict] = {}
    for line in (REPO / "models/holdout_log.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            entries[(e["season"], e["week"], e["player_id"])] = e
    w14 = [e for (s, wk, _pid), e in entries.items() if (s, wk) == (2026, 14)]
    by: dict[str, list[dict]] = defaultdict(list)
    for e in w14:
        by[e["position"]].append(e)

    positions = {}
    for pos in POS:
        rows = sorted(
            [(pts(e["preds"]), e["player_display_name"], e["team"]) for e in by.get(pos, [])],
            reverse=True,
        )
        positions[pos] = [
            {"rank": i, "name": n, "team": t, "pts": p}
            for i, (p, n, t) in enumerate(rows[:10], 1)
        ]

    # ---- defense (latest entry per team; sort by board_rank) ----
    def_by_team: dict[str, dict] = {}
    for line in (REPO / "models/holdout_log_def.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            if e["season"] == 2026 and e["week"] == 14:
                def_by_team[e["team"]] = e
    def_rows = sorted(def_by_team.values(), key=lambda r: r["board_rank"])
    defense = [
        {
            "rank": i,
            "team": r["team"],
            "opp": r["opp"],
            "proj_allwd": r["proj_allwd"],
            "pred_d_st": r["d_st"],
        }
        for i, r in enumerate(def_rows, 1)
    ]

    out = {
        "season": 2026,
        "week": 14,
        "scoring": "ESPN Standard (non-PPR)",
        "limit": "top-10/pos offense + full D/ST board",
        "n_offense_logged": len(w14),
        "n_defense_logged": len(defense),
        "positions": positions,
        "defense": defense,
    }
    (REPO / "models/w14_board.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"OFFENSE w14: {len(w14)} players logged | DEFENSE w14: {len(defense)} teams logged")
    for pos in POS:
        print(
            f"  {pos}: "
            + ", ".join(f"{r['name']}({r['team']}) {r['pts']}" for r in positions[pos][:5])
        )
    print(
        "  D/ST top-5:",
        ", ".join(f"{d['team']}(vs {d['opp']}) {d['pred_d_st']}" for d in defense[:5]),
    )
    print("\nwrote models/w14_board.json")


if __name__ == "__main__":
    main()
