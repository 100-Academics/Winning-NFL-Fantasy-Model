"""Generate notebooks/w14_board.html (and optionally render docs/week14_board*.png).

Reads:
  models/w14_board.json
  models/holdout_score.json
  models/holdout_score_def.json

Writes:
  notebooks/w14_board.html
  docs/week14_board.png       (when --render is passed)
  docs/week14_board_hero.png  (when --render is passed)

Run:
  uv run python notebooks/_gen_w14_html.py --render
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def _build_html() -> str:
    board = json.loads((REPO / "models/w14_board.json").read_text(encoding="utf-8"))
    hs = json.loads((REPO / "models/holdout_score.json").read_text(encoding="utf-8"))["weeks"]
    hsd = json.loads((REPO / "models/holdout_score_def.json").read_text(encoding="utf-8"))["weeks"]

    w13 = hs["2026_w13"]
    w12 = hs["2026_w12"]
    w13d = hsd["2026_w13"]
    w12d = hsd["2026_w12"]
    w13_full = w13.get("full_log_zeroed_inclusive", {})

    off_data = {
        pos: [
            {"rank": r["rank"], "name": r["name"], "team": r["team"], "pts": round(r["pts"], 2)}
            for r in board["positions"].get(pos, [])
        ]
        for pos in ["QB", "RB", "WR", "TE"]
    }
    def_data = [
        {"team": d["team"], "opp": d["opp"], "pa": d["proj_allwd"], "dst": d["pred_d_st"]}
        for d in board["defense"]
    ]

    # Build season trends dynamically from the scored holdout JSONs.
    off_parts = []
    n_beat = 0
    n_scored_wks = 0
    for wk in range(1, 14):
        key = f"2026_w{wk:02d}"
        if wk == 6 or key not in hs:
            if wk == 6:
                off_parts.append("(w6 skipped)")
            continue
        agg = hs[key]["aggregate"]
        n_scored_wks += 1
        if agg["model"]["mae"] < min(agg["trailing3"]["mae"], agg["last_game"]["mae"]):
            n_beat += 1
        rho_s = f"w{wk} {agg['model']['spearman']:+.3f}"
        off_parts.append(f"<b>{rho_s}</b>" if wk == 13 else rho_s)

    def_parts = []
    for wk in range(3, 14):
        key = f"2026_w{wk:02d}"
        if wk == 6 or key not in hsd:
            continue
        d = hsd[key]
        gap = d["top5_mean_act_d_st"] - d["rest_mean_act_d_st"]
        s = f"w{wk} {gap:+.2f}".replace("-", "&minus;")
        def_parts.append(f"<b>{s}</b>" if wk == 13 else s)

    recap = {
        "off": [
            {
                "w": "w13",
                "n": w13["aggregate"]["n"],
                "mae": round(w13["aggregate"]["model"]["mae"], 2),
                "rho": round(w13["aggregate"]["model"]["spearman"], 3),
                "tr3": round(w13["aggregate"]["trailing3"]["spearman"], 3),
                "last": round(w13["aggregate"]["last_game"]["spearman"], 3),
            },
            {
                "w": "w12",
                "n": w12["aggregate"]["n"],
                "mae": round(w12["aggregate"]["model"]["mae"], 2),
                "rho": round(w12["aggregate"]["model"]["spearman"], 3),
                "tr3": round(w12["aggregate"]["trailing3"]["spearman"], 3),
                "last": round(w12["aggregate"]["last_game"]["spearman"], 3),
            },
        ],
        "def": [
            {
                "w": "w13",
                "n": w13d["n_scored"],
                "rho": round(w13d["spearman_pred_vs_act"], 3),
                "gap": round(w13d["top5_mean_act_d_st"] - w13d["rest_mean_act_d_st"], 2),
                "top5": w13d["top5_actual_ranks"],
            },
            {
                "w": "w12",
                "n": w12d["n_scored"],
                "rho": round(w12d["spearman_pred_vs_act"], 3),
                "gap": round(w12d["top5_mean_act_d_st"] - w12d["rest_mean_act_d_st"], 2),
                "top5": w12d["top5_actual_ranks"],
            },
        ],
        "trend": {
            "off": " &rarr; ".join(off_parts),
            "def": " &rarr; ".join(def_parts),
        },
    }

    w13_a = w13["aggregate"]
    w13_gap = w13d["top5_mean_act_d_st"] - w13d["rest_mean_act_d_st"]
    w13_full_agg = w13_full.get("aggregate", {})
    w13_zero_note = ""
    if w13_full_agg:
        w13_zero_note = (
            f" Full pre-injury-report log (n={w13_full['n_scored']}, "
            f"{w13_full['n_zeroed']} zeroed backups/late inactives): "
            f"model {w13_full_agg['model']['mae']:.2f} ({w13_full_agg['model']['spearman']:+.3f}) "
            f"vs tr3 {w13_full_agg['trailing3']['mae']:.2f} ({w13_full_agg['trailing3']['spearman']:+.3f})."
        )

    n_off = board["n_offense_logged"]
    n_def = board["n_defense_logged"]

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Week 14 Board + W13 Recap</title>
<style>
  * { box-sizing: border-box; }
  :root {
    --foreground: #f2f6fc; --muted-foreground: #8b99b3; --accent: #4d9fff;
    --border: #243149; --card: #101828;
  }
  body { font: 13px/1.35 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
         color: var(--foreground); background: #0a0f1e; margin: 0; padding: 24px 16px; }
  .wrap { max-width: 760px; }
  h1 { font-size: 15px; font-weight: 700; margin: 0 0 2px; }
  .sub { color: var(--muted-foreground); font-size: 11.5px; margin: 0 0 16px; }
  .sec { font-size: 12px; text-transform: uppercase; letter-spacing: .06em;
         color: var(--muted-foreground); margin: 20px 0 8px; font-weight:700; }
  .pos { margin-bottom: 16px; }
  .pos h2 { font-size: 11.5px; text-transform: uppercase; letter-spacing: .06em;
            color: var(--muted-foreground); margin: 0 0 6px; display:flex; gap:8px; align-items:baseline; }
  .pos h2 .n { font-size: 10px; font-weight: 500; opacity:.7; letter-spacing:0; text-transform:none; }
  .row { display: grid; grid-template-columns: 18px 1fr; gap: 8px; align-items: center; margin: 3px 0; }
  .rank { text-align:right; color: var(--muted-foreground); font-size: 11px; font-variant-numeric: tabular-nums; }
  .cell { position: relative; }
  .bar { height: 24px; border-radius: 5px; background: color-mix(in srgb, var(--accent) 46%, transparent);
         border: 1px solid color-mix(in srgb, var(--accent) 58%, transparent); min-width: 2px; }
  .lab { position: absolute; left: 9px; top: 50%; transform: translateY(-50%); display:flex;
         align-items:center; gap:8px; white-space:nowrap; }
  .name { font-weight: 600; font-size: 12px; }
  .team { color: var(--muted-foreground); font-size: 10.5px; font-weight:500; }
  .opp { color: var(--muted-foreground); font-size: 10.5px; font-weight:500; }
  .pts { position:absolute; right:8px; top:50%; transform:translateY(-50%);
         font-variant-numeric: tabular-nums; font-weight:700; font-size:12px; }
  .top .bar { background: color-mix(in srgb, var(--accent) 50%, transparent);
              border-color: color-mix(in srgb, var(--accent) 66%, transparent); }
  .pill { font-size:9px; font-weight:700; letter-spacing:.04em; padding:1px 5px; border-radius:4px;
          background: color-mix(in srgb, var(--accent) 22%, transparent); color: var(--accent); }
  .card { border:1px solid var(--border); border-radius:8px; background: var(--card);
          padding: 10px 12px; margin: 6px 0; }
  .card .hd { font-size:12px; font-weight:700; margin-bottom:6px; }
  .grid { display:grid; grid-template-columns: 1fr 1fr; gap:10px; }
  .kpi { display:flex; align-items:baseline; gap:6px; }
  .kpi .v { font-size:20px; font-weight:800; font-variant-numeric: tabular-nums; }
  .kpi .l { font-size:11px; color: var(--muted-foreground); }
  .good { color: var(--accent); }
  .note { color: var(--muted-foreground); font-size: 11px; border-top: 1px solid var(--border);
          padding-top: 10px; margin-top: 14px; }
  .note b { color: var(--foreground); }
  table { width:100%; border-collapse: collapse; font-size: 11.5px; }
  th, td { text-align:left; padding:3px 6px; font-variant-numeric: tabular-nums; }
  th { color: var(--muted-foreground); font-weight:600; }
  td.r { text-align:right; }
</style>
</head>
<body>
<div class="wrap" id="app"></div>
<script>
const OFF = __OFF__;
const DEF = __DEF__;
const RECAP = __RECAP__;
const maxOff = Math.max(...Object.values(OFF).flat().map(d=>d.pts));
const maxDst = Math.max(...DEF.map(d=>d.dst));
const app = document.getElementById('app');

const offBlocks = Object.entries(OFF).map(([pos, rows]) => {
  const body = rows.map(d => {
    const w = Math.max(2, (d.pts/maxOff)*100);
    const top = d.rank<=1 ? ' top' : '';
    return `<div class="row${top}"><div class="rank">${d.rank}</div>
      <div class="cell"><div class="bar" style="width:${w}%"></div>
      <div class="lab"><span class="name">${d.name}</span><span class="team">${d.team}</span></div>
      <div class="pts">${d.pts.toFixed(1)}</div></div></div>`;
  }).join('');
  return `<div class="pos"><h2>${pos}<span class="n">top 10</span></h2>${body}</div>`;
}).join('');

const defBody = DEF.map((d,i) => {
  const w = Math.max(6, (d.dst/maxDst)*100);
  const top = i<5 ? ' top' : '';
  const pill = i<5 ? '<span class="pill">PICK</span>' : '';
  return `<div class="row${top}"><div class="rank">${i+1}</div>
    <div class="cell"><div class="bar" style="width:${w}%"></div>
    <div class="lab"><span class="name">${d.team}</span><span class="opp">vs ${d.opp} &middot; ${d.pa} imp</span>${pill}</div>
    <div class="pts">${d.dst.toFixed(1)}</div></div></div>`;
}).join('');

const offRows = RECAP.off.map(r =>
  `<tr><td><b>${r.w}</b></td><td class="r">${r.n}</td><td class="r">${r.mae.toFixed(2)}</td>
   <td class="r"><b>${r.rho >= 0 ? '+' : ''}${r.rho.toFixed(3)}</b></td><td class="r">${r.tr3 >= 0 ? '+' : ''}${r.tr3.toFixed(3)}</td><td class="r">${r.last >= 0 ? '+' : ''}${r.last.toFixed(3)}</td></tr>`).join('');
const defRows = RECAP.def.map(r =>
  `<tr><td><b>${r.w}</b></td><td class="r">${r.n}</td><td class="r">${r.rho >= 0 ? '+' : ''}${r.rho.toFixed(3)}</td>
   <td class="r"><b>${r.gap >= 0 ? '+' : ''}${r.gap.toFixed(2)}</b></td><td class="r">${r.top5.join(' / ')}</td></tr>`).join('');

app.innerHTML = `
<h1>2026 &mdash; Week 14 Board <span style="opacity:.55;font-weight:500">+ W13 recap</span></h1>
<div class="sub">ESPN Standard (non-PPR) &middot; W14 logged 2026-12-11 00:25 &middot; __NOFF__ offense / __NDEF__ D/ST (ARI/DAL bye; pre-kickoff for 14 Sun/Mon games Dec 13&ndash;14) &middot; W13 scored (played-only MAE __W13MAE__ beats both; D/ST +__W13GAP__)</div>

<div class="sec">Most recent scored weeks (W13 played-only __W13N__ / full log __W13FULLN__; W12 clean replay)</div>
<div class="grid">
  <div class="card">
    <div class="hd">Offense &mdash; model vs baselines</div>
    <div class="kpi"><span class="v good">__W13MAE__</span><span class="l">W13 played-only MAE (vs tr3 __W13TR3MAE__ / last __W13LASTMAE__)</span></div>
    <table style="margin-top:6px"><tr><th></th><th class="r">n</th><th class="r">MAE</th><th class="r">&rho; model</th><th class="r">&rho; tr3</th><th class="r">&rho; last</th></tr>
      ${offRows}
    </table>
    <div class="sub" style="margin:6px 0 0"><b>W13</b> (played-only, n=__W13N__): model MAE <b>__W13MAE__</b> beats both baselines (tr3 __W13TR3MAE__ / last __W13LASTMAE__); tr3 edged Spearman (__W13TR3RHO__ vs __W13RHO__) on QB injury chaos.__W13ZERONOTE__ Season: <b>__NBEAT__ of __NWEEKS__</b> played-only weeks beat both on MAE. Trend: ${RECAP.trend.off}</div>
  </div>
  <div class="card">
    <div class="hd">D/ST &mdash; matchup board</div>
    <div class="kpi"><span class="v good">+__W13GAP__</span><span class="l">W13 top-5 vs rest gap (&rho; +__W13DRHO__)</span></div>
    <table style="margin-top:6px"><tr><th></th><th class="r">n</th><th class="r">&rho; board</th><th class="r">top-5 gap</th><th class="r">top-5 act. ranks</th></tr>
      ${defRows}
    </table>
    <div class="sub" style="margin:6px 0 0"><b>W13</b>: strong week &mdash; &rho; <b>+__W13DRHO__</b>, gap <b>+__W13GAP__</b> (top-5 mean __W13DT5__ vs rest __W13DREST__; TB #3&rarr;4, PHI #4&rarr;5, DEN #1&rarr;7). 6 straight positive weeks. Trend: ${RECAP.trend.def}</div>
  </div>
</div>

<div class="sec">Week 14 &mdash; Offense (top 10 per position)</div>
${offBlocks}

<div class="sec">Week 14 &mdash; D/ST Board (all __NDEF__)</div>
${defBody}

<div class="note">
  <b>Offense (frozen pre-2026 V6 + W13 depth-role / room-cap pipeline, 93 features):</b> W14 logged at 2026-12-11 00:25 EST (__NOFF__ eligible players; ARI/DAL on bye; Lamar Jackson on RES). <b>Timing note:</b> MIN @ NE (10&ndash;9) kicked off Thursday Dec 10 20:15 ET just before the log; the scheduled panel uses strictly week &le;13 features and pre-game Vegas lines, and all 14 remaining Sun/Mon games (Dec 13&ndash;14) are pre-kickoff (logged prior to Friday/Sunday final inactive reports).
  <br><br>
  <b>D/ST board (matchup baseline):</b> rank by opponent&rsquo;s Vegas implied team total, lowest first. W14 top-5: <b>CHI</b> (12.5 imp, vs MIA), <b>SEA</b> (15.5, vs NYG), <b>JAX</b> (16.0, vs PIT), <b>CLE</b> (16.2, vs ATL), <b>MIN</b> (17.5, vs NE); sits: <b>TEN</b> (31.5 imp, vs DET), <b>MIA</b> (28.0, vs CHI), <b>GB</b> (26.5, vs BUF), <b>LA</b> (26.0, vs SF), <b>NO</b> (25.5, vs CAR).
  <br><br>
  <b>Score after Monday Dec 14:</b> <code>src.holdout</code> / <code>src.holdout_def --season 2026 --week 14 --score</code>.
</div>`;
</script>
</body>
</html>
"""

    return (
        html.replace("__OFF__", json.dumps(off_data, indent=2))
        .replace("__DEF__", json.dumps(def_data))
        .replace("__RECAP__", json.dumps(recap))
        .replace("__NOFF__", str(n_off))
        .replace("__NDEF__", str(n_def))
        .replace("__W13N__", str(w13_a["n"]))
        .replace("__W13FULLN__", str(w13_full_agg.get("n", w13_a["n"])))
        .replace("__W13MAE__", f"{w13_a['model']['mae']:.2f}")
        .replace("__W13TR3MAE__", f"{w13_a['trailing3']['mae']:.2f}")
        .replace("__W13LASTMAE__", f"{w13_a['last_game']['mae']:.2f}")
        .replace("__W13RHO__", f"{w13_a['model']['spearman']:+.3f}")
        .replace("__W13TR3RHO__", f"{w13_a['trailing3']['spearman']:+.3f}")
        .replace("__W13ZERONOTE__", w13_zero_note)
        .replace("__NBEAT__", str(n_beat))
        .replace("__NWEEKS__", str(n_scored_wks))
        .replace("__W13GAP__", f"{w13_gap:.2f}")
        .replace("__W13DRHO__", f"{w13d['spearman_pred_vs_act']:.3f}")
        .replace("__W13DT5__", f"{w13d['top5_mean_act_d_st']:.2f}")
        .replace("__W13DREST__", f"{w13d['rest_mean_act_d_st']:.2f}")
    )


def _render_pngs(html_path: Path) -> None:
    import numpy as np
    from PIL import Image

    if not EDGE_EXE.exists():
        raise SystemExit(f"Edge executable not found at {EDGE_EXE}")
    docs = REPO / "docs"
    docs.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp_png = Path(td) / "board_raw.png"
        prof_dir = Path(td) / "edge_profile"
        url = html_path.resolve().as_uri()
        cmd = [
            str(EDGE_EXE),
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={prof_dir}",
            "--force-device-scale-factor=2",
            "--window-size=860,3400",
            "--virtual-time-budget=2000",
            f"--screenshot={tmp_png}",
            url,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        im = Image.open(tmp_png).convert("RGB")
        arr = np.array(im)
        bg = arr[-1, -1]
        nonbg = np.where(np.abs(arr.astype(int) - bg.astype(int)).sum(axis=2) > 4)[0]
        bottom = min(arr.shape[0], int(nonbg.max()) + 49)
        full = im.crop((0, 0, im.width, bottom))
        full_path = docs / "week14_board.png"
        full.save(full_path)
        print(f"wrote {full_path} {full.size}")

        # Crop hero right after QB #10 (at the section gap >= 18px before RB heading).
        hero_h = 1500
        diff = np.abs(arr.astype(int) - bg.astype(int)).sum(axis=2).max(axis=1)
        run_start = None
        for y in range(1380, min(1700, arr.shape[0])):
            if diff[y] <= 4:
                if run_start is None:
                    run_start = y
            else:
                if run_start is not None and (y - run_start) >= 18:
                    hero_h = run_start + 24
                    break
                run_start = None
        hero = full.crop((0, 0, full.width, min(hero_h, full.height)))
        hero_path = docs / "week14_board_hero.png"
        hero.save(hero_path)
        print(f"wrote {hero_path} {hero.size}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render", action="store_true", help="also render docs/week14_board*.png")
    args = ap.parse_args()

    out_html = REPO / "notebooks/w14_board.html"
    out_html.write_text(_build_html(), encoding="utf-8")
    board = json.loads((REPO / "models/w14_board.json").read_text(encoding="utf-8"))
    print(f"wrote {out_html} ({board['n_offense_logged']} offense, {board['n_defense_logged']} D/ST)")
    if args.render:
        _render_pngs(out_html)


if __name__ == "__main__":
    main()
