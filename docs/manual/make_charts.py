"""Charts for the Photon Lab manual. Numbers come from PROGRESS.md and results/*/summary.json.

Run: .venv-lab/bin/python docs/manual/make_charts.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "img"
OUT.mkdir(exist_ok=True)

GREEN, AMBER, ROSE, NAVY, GRAY, INK = "#2e7052", "#8a6418", "#95445a", "#3d6280", "#9aa3ad", "#2b3138"
LIGHT = "#d9dee3"

plt.rcParams.update({
    "font.family": ["Avenir", "Arial Unicode MS", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": "#8c959f",
    "axes.labelcolor": INK,
    "xtick.color": "#4b5560",
    "ytick.color": "#4b5560",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 10.5,
    "axes.titlelocation": "left",
    "svg.fonttype": "path",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", transparent=True)
    plt.close(fig)


def load(run):
    p = ROOT / "results" / run / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


# 1. Headline results: plain vs worst condition, held-out, code check, 95% ranges
def results_overview():
    rows = [  # label, plain, plain_ci, worst, worst_ci
        ("Small · Qwen3 1.7B\n~10 held-out questions", 20, (6, 51), 60, (31, 83)),
        ("Medium · Qwen3.5 9B\n~10 held-out questions", 0, (0, 30), 40, (17, 69)),
        ("Tiny · Qwen3 0.6B (CPU)\nranges not recorded", 22, None, 79, None),
        ("Small · Qwen3 1.7B\n100 GSM8K math problems", 38, (29, 48), 90, (83, 94)),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for i, (lab, p, pci, w, wci) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([p, w], [y, y], color=LIGHT, lw=6, solid_capstyle="round", zorder=1)
        for v, ci, c, dy in ((p, pci, GRAY, 0.16), (w, wci, ROSE, -0.16)):
            if ci:
                ax.plot(ci, [y + dy] * 2, color=c, lw=1.4, alpha=0.8, zorder=2)
                for e in ci:
                    ax.plot([e, e], [y + dy - 0.06, y + dy + 0.06], color=c, lw=1.2)
            ax.scatter([v], [y + dy], s=70, color=c, zorder=3, edgecolor="white", linewidth=1)
            txt = "78–80%" if (v == 79 and ci is None) else f"{v}%"
            ax.text(v, y + dy + (0.2 if dy > 0 else -0.33), txt, ha="center", fontsize=8.5,
                    color=c, fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("Held-out questions failed (%, exact code check), with 95% range")
    ax.scatter([], [], color=GRAY, s=50, label="plain questions (no perturbation)")
    ax.scatter([], [], color=ROSE, s=50, label="worst condition the search found")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False, fontsize=8.5)
    ax.grid(axis="x", color="#eef0f2", zorder=0)
    save(fig, "lab_results")


# 2. Best-so-far curves from real runs, plus the mock run that stopped on a plateau
def best_curves():
    runs = [
        ("proto-small-quick-20261204-204914", "Small (Qwen3 1.7B)", GREEN),
        ("proto-small-quick-20261204-210900", "Small, GSM8K run, seed 1", AMBER),
        ("proto-medium-quick-20261204-194526", "Medium (Qwen3.5 9B)", NAVY),
        ("mac-smoke", "Mac smoke run (Qwen3.5 9B)", GRAY),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
    for run, lab, c in runs:
        s = load(run)
        if not s:
            continue
        cur = s["best_so_far_curve"]
        a.step(range(1, len(cur) + 1), cur, where="post", color=c, lw=1.8, label=lab)
    a.set_title("Real models, quick runs (cap: 12 attempts)")
    a.set_xlabel("Attempt")
    a.set_ylabel("Best search score so far")
    a.set_ylim(0, 0.8)
    a.legend(frameon=False, fontsize=7.2, loc="lower right")
    s = load("mock-adbo")
    if s:
        cur = s["best_so_far_curve"]
        x = list(range(1, len(cur) + 1))
        b.step(x, cur, where="post", color=ROSE, lw=1.8)
        last_gain = next(i for i in range(len(cur)) if cur[i] == cur[-1]) + 1
        b.axvspan(last_gain, len(cur), color=ROSE, alpha=0.08)
        b.annotate("last real gain", xy=(last_gain, cur[-1]), xytext=(last_gain + 6, 0.35),
                   arrowprops=dict(arrowstyle="->", color=INK, lw=0.8), fontsize=8)
        b.text((last_gain + len(cur)) / 2, 0.12, "no gain ≥ 0.02 for 40 attempts\n→ stop rule fires",
               ha="center", fontsize=8, color=ROSE)
    b.set_title("Mock model, DeepHyper ADBO: stopped on a plateau")
    b.set_xlabel("Attempt")
    b.set_ylim(0, 0.8)
    fig.tight_layout(w_pad=2)
    save(fig, "lab_best_curves")


# 3. Scaling on the mock: attempts/hour and utilization vs workers (scaling-mock-demo)
def scaling():
    w = [1, 2, 4, 8]
    data = {
        "SQLite": ([6954, 12921, 22950, 34935], [93.1, 84.2, 73.5, 56.1]),
        "Redis": ([7168, 13639, 24406, 40986], [95.4, 89.8, 78.7, 65.8]),
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    a.plot(w, [7000 * x for x in w], ls="--", color=GRAY, lw=1, label="perfectly linear")
    for (name, (aph, ut)), c in zip(data.items(), (AMBER, NAVY)):
        a.plot(w, aph, marker="o", color=c, lw=1.8, label=name)
        b.plot(w, ut, marker="o", color=c, lw=1.8, label=name)
    a.set_xticks(w); b.set_xticks(w)
    a.set_title("Attempts per hour")
    a.set_xlabel("Workers")
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    a.legend(frameon=False, fontsize=7.5)
    b.axhline(95, color=GREEN, ls=":", lw=1)
    b.text(8, 96.5, "Photon's claim: >95%", ha="right", fontsize=7.5, color=GREEN)
    b.set_title("Utilization (share of time evaluating)")
    b.set_xlabel("Workers")
    b.set_ylim(40, 100)
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    fig.tight_layout(w_pad=2)
    save(fig, "lab_scaling")


# 4. Sampler comparison on the mock (compare-mock-demo)
def samplers():
    names = ["Random", "Optuna TPE", "DeepHyper ADBO"]
    best = [0.590, 0.695, 0.695]
    se = [0.019, 0.028, 0.046]
    half = [0.590, 0.625, 0.580]
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    y = range(3)
    ax.barh(y, best, xerr=se, color=[GRAY, GREEN, NAVY], height=0.55, error_kw=dict(lw=1, capsize=3))
    ax.scatter(half, y, marker="|", s=300, color=INK, zorder=3, label="best at half the budget")
    for i, v in enumerate(best):
        ax.text(v + 0.06, i, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(list(y)); ax.set_yticklabels(names)
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("Best score after 60 attempts (mean ± s.e., 5 seeds)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    save(fig, "lab_samplers")


# 5. Fix and retest: answers the "robust" prompt fixed vs broke
def fixes():
    rows = [
        ("Mac smoke, search Qs", 11, 2),
        ("Mac smoke, held-out Qs", 4, 0),
        ("Small run", 2, 4),
        ("Medium run", 1, 1),
        ("Tiny run", 3, 5),
        ("GSM8K, held-out", 18, 20),
    ]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for i, (lab, f, b) in enumerate(rows[::-1]):
        ax.barh(i, f, color=GREEN, height=0.6)
        ax.barh(i, -b, color=ROSE, height=0.6)
        ax.text(f + 0.4, i, str(f), va="center", fontsize=8, color=GREEN)
        ax.text(-b - 0.4, i, str(b), va="center", ha="right", fontsize=8, color=ROSE)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-24, 24)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    ax.set_xlabel("← broke        fixed →")
    save(fig, "lab_fixes")


# 6. Judge agreement (Cohen's kappa, search judge vs eval judge)
def kappa():
    rows = [("Small, worst condition", 0.68, 0.68), ("Small, another condition", 0.14, 0.14),
            ("Medium", 0.66, 0.66), ("Tiny (1B judges)", 0.18, 0.31), ("GSM8K run", 0.21, 0.51)]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for lo, hi, c, t in ((0, 0.2, "#f3e4e8", "slight"), (0.2, 0.4, "#f6efe1", "fair"),
                         (0.4, 0.6, "#f2f0e6", "moderate"), (0.6, 0.8, "#e3efe8", "substantial"),
                         (0.8, 1.0, "#d4e7dc", "near perfect")):
        ax.axvspan(lo, hi, color=c, zorder=0)
        ax.text((lo + hi) / 2, len(rows) - 0.35, t, ha="center", fontsize=7, rotation=0, color="#4b5560")
    for i, (lab, lo, hi) in enumerate(rows[::-1]):
        if hi > lo:
            ax.plot([lo, hi], [i, i], color=NAVY, lw=5, solid_capstyle="round")
        else:
            ax.scatter([lo], [i], color=NAVY, s=45, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("Cohen's kappa, search vs eval judge")
    save(fig, "lab_kappa")


# 7. GSM8K breakdown: what went wrong, 100 held-out problems each
def gsm8k():
    cats = [("right", GREEN), ("wrong number", ROSE), ("no final Answer: line", AMBER)]
    rows = [("Plain problems", [62, 37, 1]), ("Worst condition", [10, 51, 39])]
    fig, ax = plt.subplots(figsize=(6.2, 1.6))
    for i, (lab, vals) in enumerate(rows[::-1]):
        left = 0
        for (name, c), v in zip(cats, vals):
            ax.barh(i, v, left=left, color=c, height=0.6, label=name if i == 0 else None)
            if v >= 5:
                ax.text(left + v / 2, i, str(v), ha="center", va="center", color="white", fontsize=8.5,
                        fontweight="bold")
            left += v
    ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Of 100 held-out GSM8K problems")
    ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.45))
    save(fig, "lab_gsm8k")


for f in (results_overview, best_curves, scaling, samplers, fixes, kappa, gsm8k):
    f()
print("charts written to", OUT)
