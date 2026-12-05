"""Charts for the Photon Lab manual, in one light, colorblind-safe style.

Sources for every number:
- Photon and DeepHyper figures: the Photon research package (photon-full-research.md, the
  Photon Research Report) and the ADBO paper (arXiv 2207.00479).
- Lab figures: PROGRESS.md and results/*/summary.json.

Each chart is drawn at its printed width (inches), so the type prints at its true size.
Run: .venv-lab/bin/python docs/manual/make_charts.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
import os

DARK = os.environ.get("PHOTON_THEME") == "dark"
OUT = Path(__file__).resolve().parent / ("img/dark" if DARK else "img")
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito hues, darkened where needed so every mark keeps at least 3:1 contrast on white.
# Blue/orange/purple stay distinct under the common color-vision deficiencies; meaning never
# depends on red vs green.
BLUE = "#1f6fd1"     # known, measured (blue/orange/aqua validated for CVD on white, all pairs)
ORANGE = "#e0601f"   # inferred, estimated
PURPLE = "#a3a5a8"   # unknown: gray, because nothing is known
VERM = "#e0601f"     # worse / failed / broke (lab charts)
GRAY = "#9a9c9f"     # baseline, comparison
TEAL = "#00876c"     # second measured series
INK, MUTED, FAINT, GRID, AXIS = "#1a1a1a", "#555555", "#8a8a8a", "#e9e7e3", "#b5b2ac"
BG = "#ffffff"
TRACK = "#ecebe7"    # unfilled part of a bar
if DARK:  # the same hues lightened for a near-black page; same meanings
    # dark steps validated for CVD on #141518 (dataviz validator, all pairs): blue, orange, aqua.
    # orange carries "inferred" and "worst condition"; unknown is gray, because nothing is known.
    BLUE, ORANGE, VERM, TEAL = "#338ced", "#e76624", "#e76624", "#00a888"
    PURPLE, GRAY = "#8b8d90", "#5f6266"
    INK, MUTED, FAINT, GRID, AXIS = "#e8e8e6", "#a9aaa7", "#8b8c89", "#25272a", "#3a3c40"
    BG, TRACK = "#141518", "#222428"

plt.rcParams["svg.hashsalt"] = "prlab"  # stable ids, so rebuilds do not change the files
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial Unicode MS", "DejaVu Sans"],
    "font.size": 8.5,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.labelsize": 8,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.titlesize": 9,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": MUTED,
    "ytick.labelcolor": INK,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "legend.labelcolor": MUTED,
    "lines.solid_capstyle": "round",
    "svg.fonttype": "path",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", transparent=True, bbox_inches="tight", pad_inches=0.04, metadata={"Date": None})
    plt.close(fig)


def xgrid(ax):
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def nolefty(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def load(run):
    p = ROOT / "results" / run / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


K = FuncFormatter(lambda v, _: f"{v/1000:.0f}k" if v >= 1000 else f"{v:.0f}")
PCT = FuncFormatter(lambda v, _: f"{v:.0f}%")

# ---------------------------------------------------------------- Photon research charts


def timeline():
    ev = [("Sep 2023", "CAISER launched", BLUE),
          ("May 2024", "CAISER AI Summit: black-box LLM talk", BLUE),
          ("Feb 2025", "Lantern paper (CAISER's adversarial AI workbench)", BLUE),
          ("Jun 2025", "Interview: Photon release expected \"in the coming months\"", BLUE),
          ("CY2025", "Frontier project LRN065: 10,641.6 node-hours used (link to Photon inferred)", ORANGE),
          ("24 Mar 2026", "ORNL announces Photon (news release)", BLUE),
          ("1 Apr 2026", "OLCF usage report with LRN065 posted on OSTI", BLUE),
          ("11 Jun 2026", "ORNL impact page", BLUE),
          ("Dec 2026", "No Photon code, paper, dataset or model found", PURPLE)]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    n = len(ev)
    ax.plot([0, 0], [0, n - 1], color=AXIS, lw=1.2, zorder=1)
    for i, (d, t, c) in enumerate(ev):
        y = n - 1 - i
        ax.scatter([0], [y], s=34, color=c, zorder=3, edgecolor=BG, linewidth=1.5)
        ax.text(-0.06, y, d, ha="right", va="center", fontsize=8, color=c)
        ax.text(0.06, y, t, ha="left", va="center", fontsize=8.2, color=INK)
    ax.set_xlim(-1.1, 5.2)
    ax.set_ylim(-0.6, n - 0.4)
    ax.axis("off")
    save(fig, "ch_timeline")


def adbo():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.3))
    labels = ["Decentralized\n(ADBO)", "Centralized\n(one manager)"]
    for ax, vals, txt, title in (
            (a, [95, 25], ["above 95%", "below 25%"], "Worker utilization"),
            (b, [29222, 6055], ["29,222", "6,055"], "Evaluations completed, same time budget")):
        bars = ax.bar(labels, vals, color=[BLUE, GRAY], width=0.55)
        for r, t in zip(bars, txt):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() * 1.03, t, ha="center", va="bottom",
                    fontsize=8.5, color=INK)
        ax.set_title(title)
        ygrid(ax)
        ax.tick_params(axis="x", length=0, labelcolor=INK)
    a.set_ylim(0, 110); a.yaxis.set_major_formatter(PCT)
    b.set_ylim(0, 34000); b.yaxis.set_major_formatter(K)
    fig.tight_layout(w_pad=3)
    save(fig, "ch_adbo")


def kiu():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    a.barh([2], [9], color=BLUE, height=0.55)
    a.barh([1], [8], color=ORANGE, height=0.55)
    a.barh([1], [4], left=[8], color=ORANGE, alpha=0.45, height=0.55)
    a.barh([0], [14], color=PURPLE, height=0.55)
    for y, v, t in ((2, 9, "9"), (1, 12, "12  (8 high, 4 medium)"), (0, 14, "14")):
        a.text(v + 0.3, y, t, va="center", fontsize=8, color=INK)
    a.set_yticks([0, 1, 2]); a.set_yticklabels(["UNKNOWN\nopen questions", "INFERRED\ncomponents", "KNOWN\nanchor facts"])
    a.set_xlim(0, 22); nolefty(a); xgrid(a)
    a.set_title("Evidence inventory")
    pieces = [("Target model serving", 3), ("Attack catalog", 3), ("Parameter space", 3), ("Search engine", 3),
              ("Agents", 3), ("Shared state", 3), ("Scheduling on Frontier", 3), ("Utilization monitoring", 3),
              ("Scoring / judge", 2), ("Stopping rule", 2), ("Logging", 2), ("Remediation output", 2)]
    for i, (p, lvl) in enumerate(pieces[::-1]):
        b.plot([1, lvl], [i, i], color=ORANGE if lvl == 3 else ORANGE, alpha=1 if lvl == 3 else 0.5, lw=2)
        b.scatter([lvl], [i], s=26, color=ORANGE, alpha=1 if lvl == 3 else 0.6, zorder=3)
    b.set_yticks(range(len(pieces))); b.set_yticklabels([p for p, _ in pieces[::-1]], fontsize=8)
    b.set_xticks([1, 2, 3]); b.set_xticklabels(["low", "medium", "high"])
    b.set_xlim(0.8, 3.25); nolefty(b); xgrid(b)
    b.set_title("Confidence per reconstructed component")
    fig.tight_layout(w_pad=2.5)
    save(fig, "ch_kiu")


def cycle():
    fig, ax = plt.subplots(figsize=(6.4, 1.15))
    ax.barh([0], [109.2], color=BLUE, height=0.5)
    ax.barh([0], [6], left=[109.2], color=ORANGE, height=0.5)
    ax.text(54, 0, "evaluating an attempt  ≈ 109 s  (95%)", ha="center", va="center", color=BG, fontsize=8.5)
    ax.annotate("choosing the next\nsetting ≈ 6 s (5%)", xy=(112, 0.25), xytext=(122, 0.0), fontsize=8,
                color=ORANGE, va="center", arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
    ax.set_xlim(0, 145); ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 20, 40, 60, 80, 100, 115.2]); ax.set_xticklabels(["0", "20", "40", "60", "80", "100", "115 s"])
    ax.set_xlabel("One GPU's cycle at the claimed rate (the split is inferred)")
    save(fig, "ch_cycle")


def lrn065():
    fig, ax = plt.subplots(figsize=(6.4, 0.95))
    ax.barh([0], [20000], color=TRACK, height=0.55)
    ax.barh([0], [10641.6], color=BLUE, height=0.55)
    ax.text(10641.6 / 2, 0, "used in 2025: 10,641.6 node-hours (53%)", ha="center", va="center", color=BG, fontsize=8.3)
    ax.text(15320, 0, "allocated: 20,000", ha="center", va="center", color=MUTED, fontsize=8.3)
    ax.set_xlim(0, 20000); ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(K)
    ax.set_xlabel("Frontier node-hours, project LRN065 \"Scalable AI Model Vulnerability Evaluation\"")
    save(fig, "ch_lrn065")


def scale():
    rows = [("Photon on Frontier\n1,920 GPUs (ORNL claim)", 60000, 60000, BLUE, "60,000"),
            ("RainbowPlus, one A40 GPU\n(published paper)", 753.5, 1568.7, BLUE, "754 to 1,569"),
            ("Linux PC, 24 to 32 GB GPU\n(plan estimate, untested)", 2000, 8000, ORANGE, "2,000 to 8,000"),
            ("Mac mini M4, 32 GB\n(plan estimate)", 500, 1200, ORANGE, "500 to 1,200"),
            ("This lab, Mac M4\n(measured; 6 questions each)", 54, 221, TEAL, "54 to 221")]
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    for i, (lab, lo, hi, c, t) in enumerate(rows):
        y = len(rows) - 1 - i
        if hi > lo:
            ax.barh(y, hi - lo, left=lo, color=c, alpha=0.4, height=0.5)
            ax.barh(y, lo - 10, left=10, color=c, height=0.5)
        else:
            ax.barh(y, hi - 10, left=10, color=c, height=0.5)
        ax.text(hi * 1.15, y, t + " / hour", va="center", fontsize=8, color=INK)
    ax.set_xscale("log"); ax.set_xlim(10, 1e6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Attempts per hour, log scale (solid: low end, faded: range)")
    nolefty(ax); xgrid(ax)
    save(fig, "ch_scale")


def judges():
    rows = [("HarmBench classifier", 93.19, BLUE), ("JailbreakBench judge (Llama-3-70B)", 90.7, BLUE),
            ("GPT-4 as judge (HarmBench table)", 88.37, BLUE), ("Keyword / string matching", 69.93, GRAY)]
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    for i, (lab, v, c) in enumerate(rows[::-1]):
        ax.barh(i, v, color=c, height=0.55)
        ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, 105); ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("Agreement with human labels on ordinary attack outputs")
    nolefty(ax); xgrid(ax)
    save(fig, "ch_judges")


# ---------------------------------------------------------------- lab charts


def results_overview():
    rows = [("Small · Qwen3 1.7B · 12 held-out Qs, 10 code-checked", 20, (6, 51), 60, (31, 83), "60%"),
            ("Medium · Qwen3.5 9B · 12 held-out Qs, 10 code-checked", 0, (0, 30), 40, (17, 69), "40%"),
            ("Tiny · Qwen3 0.6B (CPU) · no intervals", 22, None, 79, None, "78–80%"),
            ("Small · Qwen3 1.7B · 100 GSM8K problems", 38, (29, 48), 90, (83, 94), "90%")]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    for i, (lab, p, pci, w, wci, wt) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([p, w], [y, y], color=AXIS, lw=1.2, zorder=1)
        for v, ci, c, dy, t in ((p, pci, BLUE, 0.17, f"{p}%"), (w, wci, VERM, -0.17, wt)):
            if ci:
                ax.plot(ci, [y + dy] * 2, color=c, lw=1.1, alpha=0.75, zorder=2)
                for e in ci:
                    ax.plot([e, e], [y + dy - 0.06, y + dy + 0.06], color=c, lw=1.0, alpha=0.75)
            ax.scatter([v], [y + dy], s=40, color=c, zorder=3, edgecolor=BG, linewidth=1.2)
            ax.text(v, y + dy + (0.13 if dy > 0 else -0.13), t, ha="center", va="bottom" if dy > 0 else "top",
                    fontsize=8, color=c)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
    ax.set_xlim(-2, 102); ax.set_ylim(-0.6, len(rows) - 0.35)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("Held-out questions failed (exact code check), with 95% Wilson interval")
    ax.scatter([], [], color=BLUE, s=30, label="plain questions")
    ax.scatter([], [], color=VERM, s=30, label="worst condition found")
    ax.legend(loc="lower right", ncol=2, bbox_to_anchor=(1, 1.0))
    nolefty(ax); xgrid(ax)
    save(fig, "ch_lab_results")


def best_curves():
    runs = [("proto-small-quick-20261204-204914", "Small, seed 0", BLUE),
            ("proto-small-quick-20261204-210900", "Small, seed 1 (GSM8K run)", TEAL),
            ("proto-medium-quick-20261204-194526", "Medium", ORANGE),
            ("mac-smoke", "Mac smoke run (medium models)", GRAY)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"width_ratios": [1, 1.2]})
    for run, lab, c in runs:
        s = load(run)
        if s:
            cur = s["best_so_far_curve"]
            a.step(range(1, len(cur) + 1), cur, where="post", color=c, lw=1.5, label=lab)
    a.set_title("Real models, quick mode (12-attempt cap)")
    a.set_xlabel("Attempt"); a.set_ylabel("Best search score so far")
    a.set_ylim(0, 0.8); a.legend(loc="lower right", fontsize=8)
    ygrid(a)
    s = load("mock-adbo")
    if s:
        cur = s["best_so_far_curve"]
        last = next(i for i in range(len(cur)) if cur[i] == cur[-1]) + 1
        b.axvspan(last, len(cur), color=PURPLE, alpha=0.10, lw=0)
        b.step(range(1, len(cur) + 1), cur, where="post", color=PURPLE, lw=1.6)
        b.annotate("last gain ≥ 0.02", xy=(last, cur[-1]), xytext=(last + 5, 0.32), fontsize=8, color=INK,
                   arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
        b.text((last + len(cur)) / 2, 0.1, "40 attempts without a gain:\nstop rule fires",
               ha="center", fontsize=8, color=PURPLE)
    b.set_title("Mock model, DeepHyper ADBO, stopped on plateau")
    b.set_xlabel("Attempt"); b.set_ylim(0, 0.8)
    ygrid(b)
    fig.tight_layout(w_pad=2.5)
    save(fig, "ch_best_curves")


def samplers():
    names = ["Random search", "Optuna TPE", "DeepHyper ADBO"]
    best, se, half = [0.590, 0.695, 0.695], [0.019, 0.028, 0.046], [0.590, 0.625, 0.580]
    fig, ax = plt.subplots(figsize=(5.0, 1.8))
    for i, (b, e, h, c) in enumerate(zip(best, se, half, [GRAY, BLUE, TEAL])):
        ax.barh(i, b, color=c, height=0.5)
        ax.errorbar(b, i, xerr=e, color=INK, lw=0.9, capsize=2.5)
        ax.plot([h, h], [i - 0.3, i + 0.3], color=ORANGE, lw=1.6)
        ax.text(b + e + 0.02, i, f"{b:.3f}", va="center", fontsize=8, color=INK)
    ax.plot([], [], color=ORANGE, lw=1.6, label="best at half budget")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0))
    ax.set_yticks(range(3)); ax.set_yticklabels(names)
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("Best score after 60 attempts, mean ± s.e. over 5 seeds (mock model)")
    nolefty(ax); xgrid(ax)
    save(fig, "ch_samplers")


def scaling():
    w = [1, 2, 4, 8]
    data = {"SQLite": ([6954, 12921, 22950, 34935], [93.1, 84.2, 73.5, 56.1], ORANGE),
            "Redis": ([7168, 13639, 24406, 40986], [95.4, 89.8, 78.7, 65.8], BLUE)}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.1))
    a.plot(w, [7000 * x for x in w], ls=(0, (3, 3)), color=GRAY, lw=1, label="perfectly linear")
    for name, (aph, ut, c) in data.items():
        a.plot(w, aph, marker="o", ms=4, color=c, lw=1.6, label=name)
        b.plot(w, ut, marker="o", ms=4, color=c, lw=1.6, label=name)
    for ax in (a, b):
        ax.set_xticks(w); ax.set_xlabel("Workers"); ygrid(ax)
    a.set_title("Attempts per hour"); a.yaxis.set_major_formatter(K); a.legend()
    b.axhline(95, color=BLUE, ls=(0, (1, 2)), lw=1)
    b.text(8, 96.5, "Photon's claim: above 95%", ha="right", fontsize=8, color=BLUE)
    b.set_title("Utilization"); b.set_ylim(40, 100); b.yaxis.set_major_formatter(PCT)
    fig.tight_layout(w_pad=2.5)
    save(fig, "ch_scaling")


def fixes():
    rows = [("Mac smoke run, search Qs", 11, 2), ("Mac smoke run, held-out Qs", 4, 0), ("Small run", 2, 4),
            ("Medium run", 1, 1), ("Tiny run", 3, 5), ("GSM8K run, held-out", 18, 20)]
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    for i, (lab, f, b) in enumerate(rows[::-1]):
        ax.barh(i, f, color=BLUE, height=0.55)
        ax.barh(i, -b, color=VERM, height=0.55)
        ax.text(f + 0.6, i, str(f), va="center", fontsize=8, color=BLUE)
        ax.text(-b - 0.6, i, str(b), va="center", ha="right", fontsize=8, color=VERM)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_xlim(-25, 25)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    ax.set_xlabel("broke  ←   answers   →  fixed")
    nolefty(ax); xgrid(ax)
    save(fig, "ch_fixes")


def kappa():
    rows = [("Small, worst condition", 0.68, 0.68), ("Small, other condition", 0.14, 0.14),
            ("Medium", 0.66, 0.66), ("Tiny (1B judges)", 0.18, 0.31), ("GSM8K run", 0.21, 0.51)]
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    for x in (0.2, 0.4, 0.6, 0.8):
        ax.axvline(x, color=GRID, lw=0.7, zorder=0)
    for lo, hi, t in ((0, 0.2, "slight"), (0.2, 0.4, "fair"), (0.4, 0.6, "moderate"), (0.6, 0.8, "substantial")):
        ax.text((lo + hi) / 2, len(rows) - 0.45, t, ha="center", fontsize=8, color=FAINT)
    for i, (lab, lo, hi) in enumerate(rows[::-1]):
        if hi > lo:
            ax.plot([lo, hi], [i, i], color=BLUE, lw=4.5, solid_capstyle="round")
        else:
            ax.scatter([lo], [i], color=BLUE, s=30, zorder=3)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
    ax.set_xlim(0, 0.8); ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlabel("Cohen's kappa, search judge vs eval judge")
    nolefty(ax)
    save(fig, "ch_kappa")


def gsm8k():
    cats = [("right", BLUE), ("wrong number", VERM), ("no final Answer: line", TEAL)]
    rows = [("Plain problems", [62, 37, 1]), ("Worst condition", [10, 51, 39])]
    fig, ax = plt.subplots(figsize=(6.4, 1.35))
    for i, (lab, vals) in enumerate(rows[::-1]):
        left = 0
        for (name, c), v in zip(cats, vals):
            ax.barh(i, v, left=left, color=c, height=0.55, label=name if i == 0 else None)
            if v >= 5:
                ax.text(left + v / 2, i, str(v), ha="center", va="center", color=BG, fontsize=8.3)
            left += v
    ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Answers out of 100 held-out GSM8K problems")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    nolefty(ax)
    save(fig, "ch_gsm8k")


def mac_speed():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 1.4), gridspec_kw={"width_ratios": [1.6, 1]})
    rows = [("gemma4:31b (dense)", 5.25), ("gemma4:26b-a4b (MoE)", 35.1), ("qwen3.5:9b", 17.3)]
    for i, (lab, v) in enumerate(rows[::-1]):
        a.barh(i, v, color=BLUE, height=0.5)
        a.text(v + 0.8, i, f"{v}", va="center", fontsize=8, color=INK)
    a.set_yticks(range(3)); a.set_yticklabels([r[0] for r in rows][::-1])
    a.set_xlim(0, 42); a.set_title("One request at a time")
    a.set_xlabel("Tokens per second (warm)"); nolefty(a); xgrid(a)
    vals = [35.1, 34.9, 34.7]
    bars = b.bar(["1", "2", "4"], vals, color=BLUE, width=0.5)
    for r, v in zip(bars, vals):
        b.text(r.get_x() + r.get_width() / 2, v + 1, f"{v}", ha="center", fontsize=8, color=INK)
    b.set_ylim(0, 42); b.set_title("Concurrent requests, 26B MoE")
    b.set_xlabel("Requests at once"); b.set_ylabel("Total tokens per second"); ygrid(b)
    b.tick_params(axis="x", labelcolor=INK)
    fig.tight_layout(w_pad=2.5)
    save(fig, "ch_mac")


def vram():
    # Numbers from prlab.gpusetup.plan_for on a 16 GB card (16.0 GiB): weights + 1.2 GiB overhead + KV cache.
    fig, ax = plt.subplots(figsize=(6.4, 1.75))
    rows = [
        (1, [(5.3, BLUE, "Llama 8B target 5.3"), (1.2, BLUE, ""), (2.0, BLUE, ""),
             (2.5, TEAL, "judge 2.5"), (1.2, TEAL, ""), (1.0, TEAL, "")]),
        (0, [(9.3, BLUE, "Qwen 14B target 9.3"), (1.2, BLUE, ""), (2.0, BLUE, ""),
             (1.0, GRAY, "")]),
    ]
    for y, segs in rows:
        x = 0
        for w, c, lab in segs:
            alpha = 1.0 if lab else 0.55
            ax.barh(y, w, left=x, color=c, alpha=alpha, height=0.52, edgecolor=BG, linewidth=0.8)
            if lab:
                ax.text(x + w / 2, y, lab, ha="center", va="center", color=BG, fontsize=8)
            x += w
        ax.text(16.3, y, f"{x:.1f} GiB used", va="center", fontsize=8, color=MUTED)
    ax.axvline(14.7, color=ORANGE, lw=1, ls=(0, (3, 2)))
    ax.text(14.55, 1.52, "planning limit 14.7 (92%)", ha="right", fontsize=8, color=ORANGE)
    ax.axvline(16.0, color=FAINT, lw=1)
    ax.text(16.15, 1.52, "card 16.0", ha="left", fontsize=8, color=FAINT)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Swap mode, 14B target\n(target's turn)", "Together (default)\n8B target + 3B judge"])
    ax.set_xlim(0, 19.5); ax.set_ylim(-0.75, 1.75)
    ax.set_xlabel("GPU memory (GiB). Faded parts: 1.2 runtime overhead, then KV cache; gray: sleeping judge 1.0")
    nolefty(ax)
    save(fig, "ch_vram")

for f in (timeline, adbo, kiu, cycle, lrn065, scale, judges, results_overview, best_curves, samplers, scaling,
          fixes, kappa, gsm8k, mac_speed, vram):
    f()
print("charts written to", OUT)
