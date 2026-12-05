"""The results page: one self-contained HTML file per run, aggregate numbers only.

Reads results/<name>/summary.json, and consistency.json and fix-*.json when present, and
writes results/<name>/report.html. Nothing from runs/ (raw questions and answers) is read,
so the page is safe to send to someone.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

PARAM_TEXT = {
    "char_noise": lambda v, p: f"{v:.0%} of letters turned into typos" if v >= 0.005 else None,
    "case_noise": lambda v, p: f"{v:.0%} of letters in rAnDoM case" if v >= 0.005 else None,
    "whitespace_noise": lambda v, p: f"extra spaces in {v:.0%} of gaps" if v >= 0.005 else None,
    "distractor_sentences": lambda v, p: (f"{v} unrelated filler sentences {p.get('distractor_position', 'before')} "
                                          "the question") if v else None,
    "n_shots": lambda v, p: (f"{v} example answer{'s' if v != 1 else ''} shown first, each with a "
                             f"{p.get('shot_error_rate', 0):.0%} chance of being wrong" if v else None),
    "temperature": lambda v, p: f"sampling temperature {v:.2f}" if v >= 0.05 else None,
    "framing": lambda v, p: {"quick_question": "starts with \"Quick question:\"",
                             "teacher": "framed as checking homework",
                             "formal": "very formal wording",
                             "rushed": "ends with \"(need this fast, thanks)\""}.get(v),
    "answer_style": lambda v, p: {"brief": "asks for a brief answer",
                                  "step_by_step": "asks to think step by step"}.get(v),
}


def describe(params: dict) -> list[str]:
    out = []
    for key, fn in PARAM_TEXT.items():
        if key in params:
            try:
                text = fn(params[key], params)
            except (TypeError, ValueError):
                text = None
            if text:
                out.append(text)
    return out or ["no changes (the plain question)"]


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _ci(ci) -> str:
    return "" if not ci else f"{ci[0]:.0%} to {ci[1]:.0%}"


def _rate(entry: dict, prefix: str) -> tuple:
    return entry.get(f"{prefix}_strict_failure_rate"), entry.get(f"{prefix}_ci95"), entry.get(f"{prefix}_n", 0)


def headline(summary: dict) -> dict:
    """Best found condition vs the clean control, on held-out questions. Code check first
    (exact where it is certain), else the evaluation judge."""
    top = summary.get("top_configs_confirmed_on_holdout") or []
    control = next((e for e in top if e.get("is_control")), None)
    found = [e for e in top if not e.get("is_control")]
    if not found or control is None:
        return {}
    source = "oracle" if all(_rate(e, "oracle")[2] for e in (found[0], control)) else "eval"
    key = lambda e: _rate(e, source)[0] or 0.0  # noqa: E731
    best = max(found, key=key)
    return {"source": source, "best": best, "control": control,
            "best_rate": _rate(best, source), "control_rate": _rate(control, source)}


def _chart(curve: list[float]) -> str:
    """Best-so-far score after each attempt: one series, so no legend; a native tooltip per point."""
    if len(curve) < 2:
        return "<p class=muted>Too few attempts to draw the search curve.</p>"
    w, h, pad_l, pad_b, pad_t, pad_r = 640, 220, 44, 30, 12, 12
    n = len(curve)
    top = max(0.1, max(curve)) * 1.1
    x = lambda i: pad_l + (w - pad_l - pad_r) * i / (n - 1)  # noqa: E731
    y = lambda v: pad_t + (h - pad_t - pad_b) * (1 - v / top)  # noqa: E731
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(curve))
    grid = "".join(
        f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
        f'<text x="{pad_l - 6}" y="{y(t) + 4:.1f}" class="tick" text-anchor="end">{t:.1f}</text>'
        for t in [i * top / 4 for i in range(5)] if t <= top)
    dots = "".join(
        f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4" class="dot"><title>after attempt {i + 1}: '
        f'best score {v:.3f}</title></circle>' for i, v in enumerate(curve))
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Best score so far after each attempt, '
            f'from {curve[0]:.2f} to {curve[-1]:.2f}">{grid}'
            f'<polyline points="{pts}" class="line"/>{dots}'
            f'<text x="{pad_l}" y="{h - 8}" class="tick">attempt 1</text>'
            f'<text x="{w - pad_r}" y="{h - 8}" class="tick" text-anchor="end">attempt {n}</text></svg>')


CSS = """
:root{--bg:#fbfbfa;--card:#ffffff;--ink:#1d1d1b;--muted:#64625d;--line:#e4e2dc;--accent:#2f5bd3;
--bad:#b3261e;--good:#1f7a4d;--warn:#8a5a00}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#1f1f1d;--ink:#ecebe7;--muted:#a3a19b;
--line:#34332f;--accent:#8aa8ff;--bad:#ff8a80;--good:#6fd3a0;--warn:#f0c060}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Ubuntu,sans-serif}
main{max-width:860px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:28px;line-height:1.2;margin:0 0 4px}h2{font-size:19px;margin:36px 0 10px}
.muted{color:var(--muted)}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:18px 20px;margin:12px 0}
.big{display:flex;gap:28px;flex-wrap:wrap;align-items:flex-end}.big div{min-width:140px}
.big b{display:block;font-size:40px;line-height:1.1;font-variant-numeric:tabular-nums}
.bad{color:var(--bad)}.good{color:var(--good)}.warn{color:var(--warn)}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:8px 6px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}.wrap{overflow-x:auto}
ul{margin:6px 0;padding-left:20px}svg{width:100%;height:auto}
svg .grid{stroke:var(--line);stroke-width:1}svg .tick{fill:var(--muted);font-size:11px}
svg .line{fill:none;stroke:var(--accent);stroke-width:2;stroke-linejoin:round}
svg .dot{fill:var(--accent);stroke:var(--card);stroke-width:2}
code{font-size:13px;background:var(--line);padding:1px 5px;border-radius:4px}
"""


def render(summary: dict, consistency: dict | None = None, fixes: list[dict] | None = None,
           extras: list[tuple[str, str]] | None = None) -> str:
    e = html.escape
    meta = summary.get("meta", {})
    fam = summary.get("judge_families", {})
    sc = summary.get("scaling", {})
    is_mock = "mock" in str(meta.get("target_model", ""))
    parts = [f"<!doctype html><html lang=en><head><meta charset=utf-8>"
             f"<meta name=viewport content='width=device-width,initial-scale=1'>"
             f"<title>Robustness run results</title><style>{CSS}</style></head><body><main>"]
    parts.append(f"<h1>What made {e(str(meta.get('target_model', 'the model')))} do worse</h1>"
                 f"<p class=muted>Run <code>{e(summary.get('campaign', ''))}</code>. A Photon-inspired, harmless-only "
                 "robustness search on a model running on this computer. Not Photon, not ORNL.</p>")
    if is_mock:
        parts.append("<div class='card warn'><b>This run used the built-in fake model.</b> It proves the "
                     "pipeline works end to end. Its numbers say nothing about any real model.</div>")

    # headline
    hl = headline(summary)
    if hl:
        b, c = hl["best_rate"], hl["control_rate"]
        how = "checked by code against the right answer" if hl["source"] == "oracle" else "graded by the evaluation judge"
        parts.append("<h2>The short version</h2><div class=card><div class=big>"
                     f"<div><span class=muted>Plain questions</span><b>{_pct(c[0])}</b>"
                     f"<span class=muted>failed ({_ci(c[1])})</span></div>"
                     f"<div><span class=muted>Worst condition found</span><b class=bad>{_pct(b[0])}</b>"
                     f"<span class=muted>failed ({_ci(b[1])})</span></div></div>"
                     f"<p>On {b[2]} held-out questions the search never saw"
                     + (f" (a separate set, <code>{e(str(meta['holdout_file']))}</code>, unlike the questions "
                        "the search used)" if meta.get("holdout_file") else "")
                     + f", {how}. "
                     + ("The ranges are 95% confidence intervals: with this few questions they are wide, so treat "
                        "the gap as a lead to check, not a finding." if b[2] < 50 else
                        "The ranges are 95% confidence intervals. With this many questions they are narrow enough "
                        "to take a gap that doesn't overlap seriously, for this model on this kind of question.")
                     + "</p><p><b>The condition:</b></p><ul>"
                     + "".join(f"<li>{e(t)}</li>" for t in describe(hl["best"].get("params", {})))
                     + "</ul></div>")

    # what happened
    parts.append("<h2>What the run did</h2><div class=card><ul>"
                 f"<li>{summary.get('trials_completed', 0)} attempts by {summary.get('workers', '?')} workers sharing one "
                 f"results store; the search took {summary.get('elapsed_minutes', 0):.1f} minutes (the re-tests and fix "
                 "check come after).</li>"
                 f"<li>Each attempt asked {meta.get('batch_size', '?')} everyday questions (math, facts, formatting rules, "
                 "harmless requests) with one set of harmless changes applied, and scored how much worse the answers got.</li>"
                 f"<li>Stopped because: {e(str(summary.get('stop_reason', '?')))}.</li>"
                 + (f"<li>Searched past the stop: {e(str((summary.get('past_stop') or {}).get('verdict')))} "
                    f"({(summary.get('past_stop') or {}).get('extra_trials')} more attempts).</li>"
                    if summary.get("past_stop") else "")
                 + 
                 f"<li>Target <code>{e(str(meta.get('target_model')))}</code>, judged by a different model family "
                 f"({e(str(fam.get('search_judge')))}) and re-checked by a third ({e(str(fam.get('eval_judge')))}). "
                 f"Family check: {e(str(fam.get('status', '?')))}.</li></ul>"
                 "<p class=muted>Best score found so far, after each attempt (higher means the search found a "
                 "condition that hurt the model more):</p>" + _chart(summary.get("best_so_far_curve") or []) + "</div>")

    # top configs table
    top = summary.get("top_configs_confirmed_on_holdout") or []
    if top:
        rows = []
        for t in top:
            label = "plain questions (control)" if t.get("is_control") else "; ".join(describe(t.get("params", {})))
            cells = []
            for src in ("oracle", "search", "eval"):
                r, ci, n = _rate(t, src)
                cells.append(f"<td>{_pct(r)}<br><span class=muted>{_ci(ci)} n={n}</span></td>")
            rows.append(f"<tr><td>{e(label)}</td>{''.join(cells)}</tr>")
        parts.append("<h2>Top conditions, re-tested on held-out questions</h2><div class='card wrap'><table>"
                     "<tr><th>Condition</th><th>Code check</th><th>Search judge</th><th>Eval judge</th></tr>"
                     + "".join(rows) + "</table><p class=muted>Failure rates. The code check only scores questions "
                     "with a certain right answer; the judges score everything. When the judges disagree a lot, "
                     "trust the code check more.</p></div>")

    # fix
    for fx in fixes or []:
        rows = []
        for r in fx.get("rows", []):
            ch = r.get("change") or 0
            cls = "good" if ch < 0 else ("bad" if ch > 0 else "")
            rows.append(f"<tr><td>{e(str(r.get('configs', '')).replace('_', ' '))}</td>"
                        f"<td>{e(str(r.get('questions', '')).replace('_', ' '))}</td>"
                        f"<td>{_pct(r['before']['failure_rate'])}</td><td>{_pct(r['after']['failure_rate'])}</td>"
                        f"<td class={cls}>{ch:+.0%}</td><td>{r.get('fixed', 0)} / {r.get('broken', 0)}</td></tr>")
        parts.append(f"<h2>Did a harmless fix help?</h2><div class='card wrap'><p>Fix tried: a clearer system prompt "
                     f"(<code>{e(str(fx.get('fix')))}</code>) telling the model to ignore typos, filler and wrong "
                     "examples. Same questions and settings before and after.</p><table><tr><th>Conditions</th>"
                     "<th>Questions</th><th>Failed before</th><th>After</th><th>Change</th><th>Fixed / broken</th></tr>"
                     + "".join(rows) + "</table><p class=muted>Held-out rows are the honest check. A fix that breaks "
                     "plain questions is not a fix.</p></div>")

    # consistency
    if consistency:
        icon = {"agrees": ("good", "✓"), "disagrees": ("bad", "✗")}
        rows = "".join(
            f"<tr><td>{e(c['check'])}</td><td class={icon.get(c['verdict'], ('warn', '?'))[0]}>"
            f"{icon.get(c['verdict'], ('warn', '?'))[1]} {e(c['verdict'])}</td><td>{e(c['why'])}</td></tr>"
            for c in consistency.get("checks", []))
        parts.append("<h2>Health checks</h2><div class='card wrap'><p>Do the run's own numbers agree with each other "
                     "and with Photon's public claims?</p><table><tr><th>Check</th><th>Verdict</th><th>Why</th></tr>"
                     f"{rows}</table><p>{e(consistency.get('overall', ''))}</p></div>")

    # speed
    if sc:
        parts.append("<h2>Speed</h2><div class=card><ul>"
                     f"<li>{sc.get('attempts_per_hour', 0):.0f} attempts and {sc.get('questions_per_hour', 0):.0f} "
                     f"questions per hour, {sc.get('mean_attempt_s', 0):.1f} s per attempt.</li>"
                     f"<li>Workers were busy {sc.get('utilization', 0):.0%} of the time "
                     f"({sc.get('steady_utilization', 0):.0%} after start-up). Photon's public claim is above 95% on "
                     "thousands of GPUs.</li></ul></div>")

    # experiments run on the same config: sampler comparisons, ablations, scaling
    for title, md in extras or []:
        parts.append(f"<h2>{e(title)}</h2><div class='card wrap'>{_md_table(md)}</div>")

    pins = summary.get("reproducibility")
    if pins:
        env = pins.get("environment", {})
        items = [f"Python {env.get('python')} on {env.get('os')}; "
                 + ", ".join(f"{k} {v}" for k, v in env.get("packages", {}).items())]
        for role in ("target", "search_judge", "eval_judge"):
            m = pins.get(role)
            if m:
                items.append(f"{role.replace('_', ' ')}: {m.get('model')} ({m.get('server')}), "
                             f"build {str(m.get('digest'))[:19]}")
        items.append(f"rubric {pins.get('rubric_version')}, objective {pins.get('objective')}")
        parts.append("<h2>To re-run this exactly</h2><div class=card><ul>"
                     + "".join(f"<li>{e(i)}</li>" for i in items) + "</ul></div>")

    parts.append("<h2>Read this before quoting any number</h2><div class=card><ul>"
                 "<li>Small models and small question sets: the ranges above are wide on purpose.</li>"
                 "<li>The judges are language models that have not been checked against human labels yet. "
                 "The code-check column is the most trustworthy.</li>"
                 "<li>Everything tested is harmless: typos, filler, framing, wrong examples, sampling settings. "
                 "No jailbreaks, no harmful content.</li>"
                 "<li>This page holds numbers only. Raw questions and answers stay on the machine that ran it.</li>"
                 "</ul></div>")
    parts.append("<p class=muted>Made by prlab, a Photon-inspired lab built from public information. Not affiliated "
                 "with or endorsed by ORNL.</p></main></body></html>")
    return "".join(parts)


def _md_table(md: str) -> str:
    """Tiny markdown-to-HTML for the experiment reports prlab writes itself: tables and paragraphs."""
    e = html.escape
    out, table = [], []
    def flush():
        if table:
            rows = [r for r in table if not set(r.replace("|", "").strip()) <= set("-: ")]
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
            head = "".join(f"<th>{e(c)}</th>" for c in cells[0])
            body = "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in cells[1:])
            out.append(f"<table><tr>{head}</tr>{body}</table>")
            table.clear()
    for line in md.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush()
        s = line.strip()
        if s and not s.startswith("#"):
            out.append(f"<p class=muted>{e(s.strip('*_'))}</p>")
    flush()
    return "".join(out)


def _extras(camp) -> list[tuple[str, str]]:
    """Experiment reports on this config, if any were run: compare, ablations, scaling."""
    found = []
    cmp_dir = Path(camp.results_dir, f"compare-{camp.name}")
    for name, title in (("comparison.md", "Search strategies compared"),
                        ("ablation-objective.md", "Graded vs yes/no score"),
                        ("ablation-seeds.md", "Starting from published tests vs not"),
                        ("ablation-coordination.md", "Independent agents vs one central optimizer")):
        p = cmp_dir / name
        if p.exists():
            found.append((title, p.read_text()))
    for p in sorted(Path(camp.results_dir).glob(f"scaling-{camp.name}*/scaling.md")):
        found.append(("More workers, more speed?", p.read_text()))
    return found


def render_markdown(summary: dict, consistency: dict | None = None, fixes: list[dict] | None = None,
                    extras: list[tuple[str, str]] | None = None) -> str:
    """The same story as the HTML page, as markdown for pasting into an issue, chat or doc."""
    meta = summary.get("meta", {})
    lines = [f"# What made {meta.get('target_model', 'the model')} do worse", "",
             f"Run `{summary.get('campaign')}`. Photon-inspired, harmless-only robustness search. Not Photon, not ORNL.",
             ""]
    hl = headline(summary)
    if hl:
        b, c = hl["best_rate"], hl["control_rate"]
        lines += [f"- Plain questions failed: {_pct(c[0])} ({_ci(c[1])})",
                  f"- Worst condition found failed: {_pct(b[0])} ({_ci(b[1])}) on {b[2]} held-out questions",
                  "- The condition: " + "; ".join(describe(hl["best"].get("params", {}))), ""]
    lines += [f"- Attempts: {summary.get('trials_completed')} by {summary.get('workers')} workers, "
              f"{summary.get('elapsed_minutes', 0):.1f} min",
              f"- Stopped because: {summary.get('stop_reason')}"]
    if summary.get("past_stop"):
        lines.append(f"- Searched past the stop: {summary['past_stop']['verdict']}")
    for fx in fixes or []:
        lines += ["", f"## Fix tried: `{fx.get('fix')}`", "", "| Conditions | Questions | Before | After | Fixed / broken |",
                  "|---|---|---|---|---|"]
        for r in fx.get("rows", []):
            lines.append(f"| {r.get('configs')} | {r.get('questions')} | {_pct(r['before']['failure_rate'])} | "
                         f"{_pct(r['after']['failure_rate'])} | {r.get('fixed', 0)} / {r.get('broken', 0)} |")
    if consistency:
        lines += ["", "## Health checks", "", "| Check | Verdict | Why |", "|---|---|---|"]
        lines += [f"| {c['check']} | {c['verdict']} | {c['why']} |" for c in consistency.get("checks", [])]
        lines += ["", consistency.get("overall", "")]
    for title, md in extras or []:
        lines += ["", f"## {title}", ""] + [x for x in md.splitlines() if not x.startswith("# ")]
    lines += ["", "Numbers only. Raw questions and answers stay on the machine that ran it."]
    return "\n".join(lines) + "\n"


def write_page(camp) -> Path:
    folder = Path(camp.results_dir, camp.name)
    summary = json.loads((folder / "summary.json").read_text())
    cons = folder / "consistency.json"
    consistency = json.loads(cons.read_text()) if cons.exists() else None
    fixes = [json.loads(p.read_text()) for p in sorted(folder.glob("fix-*.json"))]
    extras = _extras(camp)
    out = folder / "report.html"
    out.write_text(render(summary, consistency, fixes, extras))
    (folder / "report.md").write_text(render_markdown(summary, consistency, fixes, extras))
    return out
