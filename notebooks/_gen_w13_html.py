"""Regenerate the W13 board HTML widget from models/w13_board.json.

Reproducible display step for the W13 board fix (2026-12-02): reads the fixed
offense top-10 + D/ST board, keeps the still-valid W12/W11 recap, and emits a
self-contained themed widget (app CSS vars) with a note footer that documents
the live-path fix + the A/B result.

Run:  uv run python notebooks/_gen_w13_html.py
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
board = json.loads((REPO / "models/w13_board.json").read_text(encoding="utf-8"))

# Offense top-10 per position (rank, name, team, pts).
OFF = {}
for pos in ["QB", "RB", "WR", "TE"]:
    OFF[pos] = [{"rank": r["rank"], "name": r["name"], "team": r["team"],
                 "pts": round(r["pts"], 2)} for r in board["positions"].get(pos, [])]

# D/ST board (team, opp, implied total, d_st points).
DEF = [{"team": d["team"], "opp": d["opp"], "pa": d["proj_allwd"],
        "dst": d["pred_d_st"]} for d in board["defense"]]

off_js = json.dumps(OFF, indent=2)
def_js = json.dumps(DEF)

# W12/W11 recap (most recent scored weeks; unchanged by the W13 fix).
RECAP = """
  off: [
    {w:"w12", n:353, mae:3.42, rho:0.772, tr3:0.632, last:0.589},
    {w:"w11", n:294, mae:3.01, rho:0.729, tr3:0.618, last:0.535}
  ],
  def: [
    {w:"w12", n:32, rho:0.225, gap:1.58, top5:[3,10,12,21,26]},
    {w:"w11", n:26, rho:0.486, gap:6.15, top5:[1,4,5,6,15]}
  ],
  trend: { off: "w1 +0.682 &rarr; w2 +0.759 &rarr; w3 +0.786 &rarr; w4 +0.786 &rarr; w5 +0.727 &rarr; (w6 skipped) &rarr; w7 +0.688 &rarr; w8 +0.678 &rarr; w9 +0.718 &rarr; w10 +0.701 &rarr; w11 +0.729 &rarr; <b>w12 +0.772</b>",
           def: "w3 &minus;1.51 &rarr; w4 +2.69 &rarr; w5 +3.96 &rarr; w7 &minus;0.55 &rarr; w8 +7.15 &rarr; w9 +6.72 &rarr; w10 +3.91 &rarr; w11 +6.15 &rarr; <b>w12 +1.58</b>" }
"""

n_off = board["n_offense_logged"]
n_def = board["n_defense_logged"]

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Week 13 Board (fixed) + W12 Recap</title>
<style>
  * { box-sizing: border-box; }
  body { font: 13px/1.35 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--foreground); }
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
const RECAP = {
__RECAP__
};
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
   <td class="r"><b>${r.rho.toFixed(3)}</b></td><td class="r">${r.tr3.toFixed(3)}</td><td class="r">${r.last.toFixed(3)}</td></tr>`).join('');
const defRows = RECAP.def.map(r =>
  `<tr><td><b>${r.w}</b></td><td class="r">${r.n}</td><td class="r">${r.rho.toFixed(3)}</td>
   <td class="r"><b>+${r.gap.toFixed(2)}</b></td><td class="r">${r.top5.join(' / ')}</td></tr>`).join('');

app.innerHTML = `
<h1>2026 &mdash; Week 13 Board <span style="opacity:.55;font-weight:500">+ W12 recap</span></h1>
<div class="sub">ESPN Standard (non-PPR) &middot; W13 re-logged pre-kickoff 2026-12-02 02:43 &middot; __NOFF__ offense / __NDEF__ D/ST (roster/injury + role + room-cap fixes applied) &middot; games Dec 3&ndash;7 &middot; W12 scored (clean replay: off +0.772, D/ST +1.58)</div>

<div class="sec">Most recent scored weeks (W12 clean replay 2026-12-01; W11 canonical 2026-11-25)</div>
<div class="grid">
  <div class="card">
    <div class="hd">Offense &mdash; model vs baselines</div>
    <div class="kpi"><span class="v">+0.772</span><span class="l">W12 Spearman (n=353, clean replay)</span></div>
    <table style="margin-top:6px"><tr><th></th><th class="r">n</th><th class="r">MAE</th><th class="r">&rho; model</th><th class="r">&rho; tr3</th><th class="r">&rho; last</th></tr>
      ${offRows}
    </table>
    <div class="sub" style="margin:6px 0 0"><b>W12</b> (clean full-model replay, n=353): model <b>+0.772</b> beats both baselines (MAE 3.42 vs tr3 3.80 / last 4.11). <b>W11</b> (canonical 294 played-only): model <b>+0.729</b> beats both. Season: <b>9 of 11</b> scored weeks beat both baselines on MAE. Trend: ${RECAP.trend.off}</div>
  </div>
  <div class="card">
    <div class="hd">D/ST &mdash; matchup board</div>
    <div class="kpi"><span class="v">+1.58</span><span class="l">W12 top-5 vs rest gap</span></div>
    <table style="margin-top:6px"><tr><th></th><th class="r">n</th><th class="r">&rho; board</th><th class="r">top-5 gap</th><th class="r">top-5 act. ranks</th></tr>
      ${defRows}
    </table>
    <div class="sub" style="margin:6px 0 0"><b>W12</b>: a weak week &mdash; gap only <b>+1.58</b> (a single-week dip, no model action). <b>W11</b>: strong, gap <b>+6.15</b>. Trend: ${RECAP.trend.def}</div>
  </div>
</div>

<div class="sec">Week 13 &mdash; Offense (top 10 per position)</div>
${offBlocks}

<div class="sec">Week 13 &mdash; D/ST Board (all 28)</div>
${defBody}

<div class="note">
  <b>W13 board fix (2026-12-02) &mdash; backups no longer rank with their starters:</b> three live-path corrections, all verified by hand on the live panel. (1) <b>Roster/injury eligibility</b> &mdash; the scheduled panel now drops non-active roster players (IR/RES/CUT/DEV/INA) and week-13 <i>Out</i> designations: <b>Purdy</b> (INA) and <b>Walker III</b> (INA) are off the slate. (2) <b>Depth-chart role</b> (new feature, A/B&rsquo;d on the clean 2025 holdout: non-negative, pooled MAE 8.07&rarr;8.03, early-season &rho; +0.005, positive on 8/16 stats) &mdash; tags QB1/QB2 and RB1/RB2 so the model can separate a starter from a backup. (3) <b>Room cap</b> &mdash; a backup&rsquo;s points are capped at 50% of the designated starter in the same (team, position) room, because backups&rsquo; trailing stats freeze at full-snap values from when they were playing. Result: <b>Darnold 17.8 (QB1) &gt; Lock 8.9 (QB2)</b>; <b>Cousins 15.8 (QB1) &gt; Murray 7.9 (QB2)</b>; KC has one bellcow, <b>Johnson 13.9</b> (de facto starter with Walker out). <b>Vac self-exclusion</b> also fixed (an Out player no longer adds their own volume to their own row; A/B within noise, adopted on correctness). Model retrained at 93 features.
  <br><br>
  <b>D/ST method (shipped, A/B&rsquo;d):</b> rank by the OPPONENT&rsquo;s Vegas implied team total, lowest first. A/B on 2024+25 (2025 clean holdout): Spearman <b>+0.345</b>, beating the best own-defense/turnover model (+0.336).
  <br><br>
  <b>Holdout status:</b> W11 +0.729, W12 +0.772 (both beat baselines). W13 re-logged pre-kickoff 2026-12-02 02:43 with the fixes; __NOFF__ offense + 28 D/ST. Score after the games: <code>src.holdout</code> / <code>src.holdout_def --season 2026 --week 13 --score</code>.
</div>`;
</script>
</body>
</html>
"""

out = (HTML.replace("__OFF__", off_js)
            .replace("__DEF__", def_js)
            .replace("__RECAP__", RECAP)
            .replace("__NOFF__", str(n_off))
            .replace("__NDEF__", str(n_def)))
(REPO / "notebooks/w13_board.html").write_text(out, encoding="utf-8")
print(f"wrote notebooks/w13_board.html ({n_off} offense, {n_def} D/ST)")
