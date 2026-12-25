"""``patchwork report``: one HTML file that explains the result without a network connection."""

from __future__ import annotations

import base64
import gzip
import html
import json
import math
from typing import Any

from .analysis import FACTOR_NAMES, Plan, export
from .compare import FAMILIAR
from .store import Store, read_trajectory

MAX_FIELD = 4000

STYLE = """
:root{--plane:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;
--mark:#257de0;--soft:#cce3fd}
@media(prefers-color-scheme:dark){:root{--plane:#0b0b0b;--surface:#191919;--ink:#efefef;
--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--mark:#338ced;--soft:#0f4a96}}
*{box-sizing:border-box}body{margin:0;background:var(--plane);color:var(--ink);
font:16px/1.55 system-ui,sans-serif}main{max-width:960px;margin:auto;padding:32px 20px 80px}
h1{font-size:28px;line-height:1.25;margin:0 0 8px}h2{font-size:20px;margin:40px 0 8px}
p{max-width:70ch}.note{color:var(--ink2);font-size:14px}
.card{background:var(--surface);border:1px solid var(--grid);border-radius:8px;padding:16px;
margin:12px 0;overflow-x:auto}.warn{border-left:4px solid var(--axis)}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px 10px;text-align:right;
border-bottom:1px solid var(--grid);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--ink2);font-weight:500}svg{display:block;max-width:100%;height:auto}
svg text{fill:var(--ink2);font:12px system-ui,sans-serif}
svg text.name{fill:var(--ink);font-size:13px}
.bar{display:inline-block;height:10px;border-radius:0 4px 4px 0;background:var(--mark);
vertical-align:middle;margin-right:6px}select,button{font:inherit;padding:6px 10px;
background:var(--surface);color:var(--ink);border:1px solid var(--axis);border-radius:6px;
max-width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--plane);
padding:10px;border-radius:6px;font-size:13px;max-height:420px;overflow:auto;margin:6px 0}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.pt:focus{outline:2px solid var(--ink)}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--surface);
padding:6px 9px;border-radius:6px;font-size:13px;display:none;max-width:300px;z-index:2}
"""

SCRIPT = """
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(e=>{
 const show=(x,y)=>{tip.textContent=e.dataset.tip;tip.style.display='block';
  tip.style.left=Math.min(x+12,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=(y+14)+'px'};
 e.addEventListener('pointermove',v=>show(v.clientX,v.clientY));
 e.addEventListener('pointerleave',()=>tip.style.display='none');
 e.addEventListener('focus',()=>{const r=e.getBoundingClientRect();show(r.right,r.top)});
 e.addEventListener('blur',()=>tip.style.display='none')});
const runs=JSON.parse(document.getElementById('runs').textContent);
const pick=document.getElementById('pick'),view=document.getElementById('view'),
 where=document.getElementById('where');let steps=[],at=0,run=null;
function add(tag,text){const e=document.createElement(tag);
 e.textContent=text;view.append(e);return e}
function draw(){view.replaceChildren();const s=steps[at];
 where.textContent=`${at+1} of ${steps.length}`;if(!s)return;
 if(s.type==='start'){(s.messages||[]).forEach(m=>{add('strong',m.role);add('pre',m.content)});
  if(s.command)add('pre',s.command.join(' '))}
 else if(s.type==='step'){add('strong',`Step ${s.n}, ${s.prompt_tokens} prompt tokens`);
  if(s.content)add('pre',s.content);
  s.calls.forEach(c=>{add('strong',`${c.name}${c.ok?'':' (error)'}`);add('pre',c.arguments);
   add('pre',c.output)});if(!s.calls.length)add('p','No tool call.')}
 else if(s.type==='end'){add('strong',`Ended: ${s.status}. Result: ${run.reason}.`);
  add('pre',run.diff||'(no changes)')}
 else add('pre',s.output||'')}
async function load(){run=runs[pick.value];if(!run)return;
 const b=Uint8Array.from(atob(run.data),c=>c.charCodeAt(0));
 steps=JSON.parse(await new Response(new Blob([b]).stream()
  .pipeThrough(new DecompressionStream('gzip'))).text());at=0;draw()}
runs.forEach((r,i)=>pick.add(new Option(
 `${r.task} | ${r.agent} | repeat ${r.repeat+1} | ${r.reason}`,i)));
pick.onchange=load;
document.getElementById('prev').onclick=()=>{at=Math.max(0,at-1);draw()};
document.getElementById('next').onclick=()=>{at=Math.min(steps.length-1,at+1);draw()};
load();
"""


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _num(value: float | None, digits: int = 0, sign: bool = False) -> str:
    if value is None or value != value:
        return "TBD"
    return f"{value:{'+' if sign else ''},.{digits}f}"


def effect_name(name: str) -> str:
    """Readable factor name."""
    return f"{name}: {FACTOR_NAMES[name]}" if name in FACTOR_NAMES else name


def effect_chart(effects: list[dict[str, Any]]) -> str:
    """Dots with intervals for the change in resolve rate, in percentage points."""
    left, width, row = 210, 860, 44
    top = max(5.0, *(100 * abs(e[k]) for e in effects for k in ("low", "high"))) * 1.1
    step = next(s for s in (1, 2, 5, 10, 20, 25, 50) if top / s <= 5)
    height = row * len(effects) + 50

    def x(value: float) -> float:
        return left + (value + top) / (2 * top) * (width - left - 20)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" '
             'aria-label="Change in resolve rate with intervals">']
    for i in range(-int(top // step), int(top // step) + 1):
        at = x(i * step)
        color = "var(--axis)" if i == 0 else "var(--grid)"
        parts.append(f'<line x1="{at:.1f}" x2="{at:.1f}" y1="8" y2="{height - 40}" '
                     f'stroke="{color}"/><text x="{at:.1f}" y="{height - 24}" '
                     f'text-anchor="middle">{i * step:+d}</text>'.replace("+0", "0"))
    for i, e in enumerate(effects):
        y = 8 + row * i + row / 2
        text = (f"{effect_name(e['name'])}: {_num(100 * e['estimate'], 1, True)} points, "
                f"interval {_num(100 * e['low'], 1, True)} to {_num(100 * e['high'], 1, True)}, "
                f"{e['verdict']}")
        parts.append(
            f'<text class="name" x="0" y="{y + 4}">{_esc(effect_name(e["name"]))}</text>'
            f'<line x1="{x(100 * e["low"]):.1f}" x2="{x(100 * e["high"]):.1f}" y1="{y}" y2="{y}" '
            'stroke="var(--mark)" stroke-width="2" stroke-linecap="round"/>'
            f'<circle cx="{x(100 * e["estimate"]):.1f}" cy="{y}" r="6" fill="var(--mark)" '
            'stroke="var(--surface)" stroke-width="2"/>'
            f'<rect class="pt" x="{left}" y="{y - row / 2}" width="{width - left}" '
            f'height="{row}" fill="transparent" tabindex="0" data-tip="{_esc(text)}"/>')
    parts.append(f'<text x="{x(0):.1f}" y="{height - 4}" text-anchor="middle">'
                 "Change in resolve rate, percentage points</text></svg>")
    return "".join(parts)


def scatter(agents: list[dict[str, Any]]) -> str:
    """Tokens per run against resolve rate, one labelled dot per agent."""
    missing = len([a for a in agents if a["tokens_per_run"] is None])
    agents = [a for a in agents if a["tokens_per_run"] is not None]
    notice = (f"<p>{missing} configuration(s) omitted: token measurements are incomplete.</p>"
              if missing else "")
    if not agents:
        return notice
    width, height, left, bottom = 860, 360, 60, 50
    top = max(a["tokens_per_run"] for a in agents) or 1.0
    size = 10 ** math.floor(math.log10(top / 4))
    tick = next(k * size for k in (1, 2, 2.5, 5, 10) if k * size * 4 >= top)
    most = 4 * tick
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" '
             'aria-label="Tokens per run against resolve rate">']

    def x(v: float) -> float:
        return left + v / most * (width - left - 70)

    def y(v: float) -> float:
        return height - bottom - v * (height - bottom - 20)

    for i in range(5):
        parts.append(
            f'<line x1="{left}" x2="{width - 20}" y1="{y(i / 4):.1f}" y2="{y(i / 4):.1f}" '
            f'stroke="var(--{"grid" if i else "axis"})"/>'
            f'<text x="{left - 8}" y="{y(i / 4) + 4:.1f}" text-anchor="end">{25 * i}%</text>'
            f'<text x="{x(most * i / 4):.1f}" y="{height - bottom + 18}" text-anchor="middle">'
            f'{_num(most * i / 4)}</text>')
    placed: list[tuple[float, float]] = []
    for a in sorted(agents, key=lambda a: a["tokens_per_run"]):
        px, py = x(a["tokens_per_run"]), y(a["rate"])
        ly = py - 12
        while any(abs(px - qx) < 60 and abs(ly - qy) < 14 for qx, qy in placed):
            ly -= 14
        placed.append((px, ly))
        tip = (f"{a['agent']}: {a['rate']:.0%} resolved, {_num(a['tokens_per_run'])} tokens "
               "per run")
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="var(--mark)" '
                     'stroke="var(--surface)" stroke-width="2"/>'
                     f'<text class="name" x="{px:.1f}" y="{ly:.1f}" text-anchor="middle">'
                     f'{_esc(a["agent"])}</text><circle class="pt" cx="{px:.1f}" cy="{py:.1f}" '
                     f'r="14" fill="transparent" tabindex="0" data-tip="{_esc(tip)}"/>')
    parts.append(f'<text x="{(left + width) / 2}" y="{height - 6}" text-anchor="middle">'
                 "Tokens per run (left is cheaper). Vertical: tasks resolved</text></svg>")
    return notice + "".join(parts)


def _effects_table(result: dict[str, Any]) -> str:
    rows = []
    for outcome, effects in result["effects"].items():
        label, scale, unit = FAMILIAR[outcome]
        label += f" ({unit.strip()})" if unit else ""
        digits = 0 if outcome == "tokens" else 1
        for e in effects:
            p = e["p_adjusted"] if e["p_adjusted"] is not None else e["p"]
            cells = [effect_name(e["name"]), label, _num(e["estimate"] * scale, digits, True),
                     f"{_num(e['low'] * scale, digits, True)} to "
                     f"{_num(e['high'] * scale, digits, True)}", f"{p:.3f}",
                     _num(e["mde"] * scale, digits), e["verdict"]]
            rows.append("<tr>" + "".join(f"<td>{_esc(c)}</td>" for c in cells) + "</tr>")
    head = ("Change", "Outcome", "Effect", "95% interval" if result["alpha"] == 0.05
            else "Interval", "p" if result["kind"] == "pair" else "Adjusted p",
            "Approx. smallest detectable", "Verdict")
    return ("<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head)
            + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def _agents_table(agents: list[dict[str, Any]]) -> str:
    head = ("Agent", "Runs", "Resolved", "Rate", "Tokens per run", "Tokens per resolved task",
            "Minutes per run", "Token coverage", "Time coverage")
    rows = "".join("<tr>" + "".join(f"<td>{_esc(c)}</td>" for c in (
        a["agent"], a["runs"], a["resolved"], f"{a['rate']:.0%}", _num(a["tokens_per_run"]),
        _num(a["tokens_per_resolved"]) if a["resolved"] else "n/a",
        _num(a["minutes_per_run"], 1),
        f"{a['measurement_coverage']['tokens']}/{a['runs']}",
        f"{a['measurement_coverage']['seconds']}/{a['runs']}")) + "</tr>" for a in agents)
    return ("<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head)
            + f"</tr></thead><tbody>{rows}</tbody></table>")


def _reasons_table(agents: list[dict[str, Any]]) -> str:
    reasons = sorted({r for a in agents for r in a["reasons"] if r != "resolved"})
    if not reasons:
        return "<p>Every run was resolved.</p>"
    most = max(a["reasons"].get(r, 0) for a in agents for r in reasons)
    rows = "".join(
        f"<tr><td>{_esc(r.replace('_', ' '))}</td>" + "".join(
            f'<td style="text-align:left"><span class="bar" '
            f'style="width:{70 * a["reasons"].get(r, 0) / most:.0f}px"></span>'
            f'{a["reasons"].get(r, 0)}</td>' for a in agents) + "</tr>" for r in reasons)
    head = "".join(f'<th style="text-align:left">{_esc(a["agent"])}</th>' for a in agents)
    return f"<table><thead><tr><th>Reason</th>{head}</tr></thead><tbody>{rows}</tbody></table>"


def _summary(result: dict[str, Any]) -> str:
    if result["evidence_scope"] == "development":
        return ("Development data only. These runs were used for feasibility checks or tuning; "
                "they are not evidence of an improvement on main or holdout tasks. "
                "Only descriptive measurements are shown.")
    if not result["complete"]:
        return (f"This experiment is not finished: {result['done']} of {result['queued']} runs. "
                "No conclusions are shown until it is.")
    if not result["effects"]:
        return "This experiment describes its agents and does not compare them."
    main = result["effects"]["resolved"]
    seen = [e for e in main if e["verdict"] != "cannot tell"]
    if result["kind"] == "pair":
        e = main[0]
        return (f"Answer: {e['verdict']}. The resolve rate changed by "
                f"{_num(100 * e['estimate'], 1, True)} points (interval "
                f"{_num(100 * e['low'], 1, True)} to {_num(100 * e['high'], 1, True)}).")
    if not seen:
        return ("No factor had a detectable effect on the resolve rate. The table shows the "
                "smallest effect that this experiment could have seen.")
    return " ".join(f"{effect_name(e['name'])} made the resolve rate {e['verdict']} "
                    f"({_num(100 * e['estimate'], 1, True)} points)." for e in seen)


def _short(event: dict[str, Any]) -> dict[str, Any]:
    def cut(v: Any) -> Any:
        if isinstance(v, str) and len(v) > MAX_FIELD:
            return v[:MAX_FIELD] + "\n[... shortened in this report ...]"
        if isinstance(v, list):
            return [cut(i) for i in v]
        return {k: cut(i) for k, i in v.items()} if isinstance(v, dict) else v
    return cut({k: v for k, v in event.items() if k != "tools"})


def build(store: Store, name: str, plan: Plan, note: str = "") -> str:
    """Build the report as one HTML string."""
    r = export(store, name, plan)
    trajectories = []
    for run in store.runs(name):
        if not run["trajectory"]:
            continue
        steps = [_short(e) for e in read_trajectory(store.root, run["trajectory"])]
        data = base64.b64encode(gzip.compress(json.dumps(steps).encode(), mtime=0)).decode()
        trajectories.append({"task": run["task"], "agent": run["agent"], "repeat": run["repeat"],
                             "reason": run["reason"], "data": data,
                             "diff": (run["diff"] or "")[:20_000]})
    embedded = json.dumps(trajectories).replace("<", "\\u003c")
    prov = r["provenance"]
    model = next(iter(prov["models"].values()))
    body = [f"<h1>Which parts of a coding agent help?</h1><p>{_esc(_summary(r))}</p>"]
    if note:
        body.append(f'<div class="card warn">{_esc(note)}</div>')
    body.append(
        "<p>Patchwork runs coding agents on real software issues, grades them with hidden tests, "
        "and separates real changes from luck. Agents get a repository and an issue, and hand in "
        "a code change. An issue counts as resolved only if the agent submits in time and all "
        "hidden tests pass.</p>")
    if r["effects"]:
        body.append("<h2>Effect on the resolve rate</h2>"
                    f'<div class="card">{effect_chart(r["effects"]["resolved"])}</div>'
                    '<p class="note">Dots are estimates and lines are intervals. An interval that '
                    "touches or crosses 0 means the direction is not certain.</p>"
                    f'<div class="card">{_effects_table(r)}</div>'
                    f'<p class="note">{_esc(r["mde_note"])}</p>')
        if r["kind"] == "factorial":
            body.append(
                '<p class="note">Each factor is on in half of the eight configurations. This '
                "design cannot separate a factor's own effect from a three-way interaction of the "
                "others, nor the pairs AB and CD, AC and BD, AD and BC from each other.</p>")
    if r["agents"]:
        body.append(f'<h2>Cost and success</h2><div class="card">{scatter(r["agents"])}</div>'
                    f'<div class="card">{_agents_table(r["agents"])}</div>'
                    "<h2>Why runs were not resolved</h2>"
                    f'<div class="card">{_reasons_table(r["agents"])}</div>')
    body.append(
        '<h2>Step through a run</h2><div class="card"><div class="row">'
        '<select id="pick" aria-label="Run"></select><button id="prev">Previous</button>'
        '<button id="next">Next</button><span id="where" class="note"></span></div>'
        '<div id="view"></div></div>')
    facts = {
        "Experiment": r["name"], "Evidence scope": r["evidence_scope"],
        "Runs": f"{r['done']} of {r['queued']}",
        "Agent time": f"{_num(r['hours'], 1)} hours",
        "Time coverage": f"{r['time_measured_runs']}/{r['done']} completed runs",
        "Infrastructure failures": r["infra_failures"], "Model": model["name"] or "not recorded",
        "Weights SHA-256": model["weights_sha256"] or "not recorded",
        "Context length": model["context_length"], "Temperature": model["temperature"],
        "Task list SHA-256": prov["tasks_sha256"],
        "Commit": (prov["git"]["commit"] or "none")
        + (" plus uncommitted changes" if prov["git"]["modified"] else ""),
        "Results SHA-256": r["data_sha256"], "Started": r["created"]}
    body.append('<h2>How to check this</h2><div class="card"><table><tbody>' + "".join(
        f"<tr><td>{_esc(k)}</td><td>{_esc(v)}</td></tr>" for k, v in facts.items())
        + "</tbody></table></div>")
    body.append("<h2>Limits of this result</h2><p>One main model, Python repositories only, one "
                "band of difficulty and a small sample. The numbers cannot be compared with public "
                "leaderboards, which use other tasks, models and limits.</p>")
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>Patchwork: {_esc(name)}</title>'
            f"<style>{STYLE}</style></head><body><main>{''.join(body)}</main>"
            '<div id="tip" role="status"></div>'
            f'<script type="application/json" id="runs">{embedded}</script>'
            f"<script>{SCRIPT}</script></body></html>")
