"""Diagrams for the Photon Lab report, drawn as plain SVG in one style.

Every diagram, including the ones redrawn from the research report, comes from this file,
so they share one font, one line weight and one quiet palette.
Run: python3 docs/manual/make_diagrams.py
"""
from pathlib import Path
from xml.sax.saxutils import escape

import os

DARK = os.environ.get("PHOTON_THEME") == "dark"
OUT = Path(__file__).resolve().parent / ("img/dark" if DARK else "img")
OUT.mkdir(parents=True, exist_ok=True)
FONT = "'Helvetica Neue', Helvetica, sans-serif"
# White page: boxes share one pale fill and a gray outline; color is only a thin outline used
# sparingly, from the same colorblind-safe set as the charts. Diagrams are shown at their natural
# size (1 px = 0.75 pt), so 11 px is the smallest text anywhere (8.25 pt on the page).
INK, MUTED, LINE, FRAME = "#1a1a1a", "#4d4d4d", "#6f6b66", "#c9c6c0"
PANEL = "#f7f6f3"
MIN_FS = 11
GREEN, AMBER, ROSE = "#1f6fd1", "#e0601f", "#e0601f"  # one blue and one orange highlight, as in the charts
STROKES = {
    "plain": "#a9a59e",   # ordinary component
    "gray": FRAME,        # group frame
    "navy": "#a9a59e",
    "green": GREEN,       # shared store / results
    "amber": AMBER,       # seed catalog, inputs
    "rose": ROSE,         # raw data, refused, failure
}
PAGE = "#fff"
if DARK:  # dark page: charcoal boxes, light gray outlines, off-white text, lighter accents
    # matches the report's dark design: boxes a step above the figure card, one blue and one orange highlight
    INK, MUTED, LINE, FRAME = "#ececea", "#a9aaa7", "#7d7f82", "#3a3c40"
    PANEL, PAGE = "#1c1e21", "#141518"
    GREEN, AMBER, ROSE = "#5fb3e6", "#e76624", "#e76624"
    STROKES = {"plain": "#5d5e62", "gray": FRAME, "navy": "#5d5e62", "green": GREEN, "amber": AMBER, "rose": ROSE}
HALO = f' stroke="{PAGE}" stroke-width="4" stroke-linejoin="round" paint-order="stroke"'


def width_px(t, fs, bold=False):
    """Rough Helvetica Neue text width, for the overflow check."""
    return len(t) * fs * (0.56 if bold else 0.52)


class D:
    def __init__(self, w, h):
        self.w, self.h, self.parts, self.name = w, h, [], ""

    def group(self, x, y, w, h, label, kind="gray", dashed=False, right=False):
        stroke = FRAME if kind in ("gray", "navy", "plain") else STROKES[kind]
        dash = ' stroke-dasharray="4 3"' if dashed else ""
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="none" '
                          f'stroke="{stroke}" stroke-width="1"{dash}/>')
        tx, anc = (x + w - 10, "end") if right else (x + 10, "start")
        self.parts.append(f'<text x="{tx}" y="{y+17}" font-size="{MIN_FS}" font-weight="600" '
                          f'fill="{MUTED}" text-anchor="{anc}">{escape(label)}</text>')
        if width_px(label, MIN_FS, True) > w - 16:
            print(f"  warn: group label too wide: {label!r}")

    def box(self, x, y, w, h, title, sub=(), kind="plain", shape="rect", bold=True, fs=12.5):
        fs = max(fs, MIN_FS + 1)
        sfs = max(fs - 1.5, MIN_FS)
        stroke = STROKES[kind]
        sw = 1.0 if kind in ("plain", "navy", "gray") else 1.6
        if shape == "cyl":
            e = 6
            self.parts.append(
                f'<path d="M{x},{y+e} a{w/2},{e} 0 0,1 {w},0 v{h-2*e} a{w/2},{e} 0 0,1 {-w},0 z" '
                f'fill="{PANEL}" stroke="{stroke}" stroke-width="{sw}"/>'
                f'<path d="M{x},{y+e} a{w/2},{e} 0 0,0 {w},0" fill="none" stroke="{stroke}" stroke-width="{sw}"/>')
        elif shape == "diamond":
            cx, cy = x + w / 2, y + h / 2
            self.parts.append(f'<polygon points="{cx},{y} {x+w},{cy} {cx},{y+h} {x},{cy}" fill="{PANEL}" '
                              f'stroke="{stroke}" stroke-width="{sw}"/>')
        else:
            self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{PANEL}" '
                              f'stroke="{stroke}" stroke-width="{sw}"/>')
        lines = [(title, fs, 600 if bold else 500, INK)] + [(s, sfs, 400, MUTED) for s in sub]
        total = sum(l[1] * 1.28 for l in lines)
        ty = y + h / 2 - total / 2 + lines[0][1] * 0.95 + (3 if shape == "cyl" else 0)
        room = w * (0.62 if shape == "diamond" else 1) - 12
        for t, size, wt, col in lines:
            if width_px(t, size, wt == 600) > room:
                print(f"  warn: text may overflow box in {self.name}: {t!r}")
            self.parts.append(f'<text x="{x+w/2}" y="{ty:.1f}" font-size="{size}" font-weight="{wt}" '
                              f'fill="{col}" text-anchor="middle">{escape(t)}</text>')
            ty += size * 1.28

    def arrow(self, pts, label=None, lpos=None, both=False, dashed=False, color=LINE, anchor="middle", head=True):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        dash = ' stroke-dasharray="4 3"' if dashed else ""
        start = ' marker-start="url(#as)"' if both else ""
        end = ' marker-end="url(#ah)"' if head else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.1"{dash}{start}{end}/>')
        if label:
            lx, ly = lpos or ((pts[0][0] + pts[-1][0]) / 2 + 6, (pts[0][1] + pts[-1][1]) / 2)
            for i, line in enumerate(label.split("\n")):
                self.text(lx, ly + i * 14, line, MIN_FS, MUTED, anchor)

    def text(self, x, y, t, size=MIN_FS, color=MUTED, anchor="middle", weight=400):
        size = max(size, MIN_FS)
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                          f'font-weight="{weight}"{HALO}>{escape(t)}</text>')

    def raw(self, svg):
        self.parts.append(svg)

    def save(self, name):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}">'
               f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
               f'orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="{LINE}"/></marker>'
               f'<marker id="as" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="7" markerHeight="7" '
               f'orient="auto"><path d="M10,1 L1,5 L10,9 z" fill="{LINE}"/></marker></defs>'
               + "".join(self.parts) + "</svg>")
        (OUT / f"{name}.svg").write_text(svg)


def lab_architecture():
    # Figure 15. Search phase on the left, checking phase as a column on the right, so the whole
    # lab fits a wide page at full size.
    d = D(1080, 450)
    d.name = "lab_architecture"
    d.box(250, 8, 260, 48, "./start.sh  →  prlab up", ["sets up Python + Ollama, runs everything below"], "navy")
    d.arrow([(380, 56), (380, 78)])
    d.group(8, 80, 744, 330, "Search phase (one machine, or several sharing one store)")

    d.box(28, 112, 180, 56, "Seed catalog", ["11 published benign tests,", "tried first (full mode)"], "amber")
    d.arrow([(118, 168), (118, 192)])
    d.box(28, 194, 180, 92, "Shared results store", ["SQLite file, or Redis", "every attempt + best score", "+ shared stop flag"],
          "green", shape="cyl")
    d.box(28, 310, 180, 84, "Stop rule", ["no gain? or a cap", "reached?"], "rose", shape="diamond")
    d.arrow([(118, 286), (118, 308)])
    d.text(126, 302, "reads best", anchor="start")

    d.group(258, 104, 204, 224, "Workers (no coordinator)", "navy")
    for i, (t, s) in enumerate([("Worker 1", "TPE or DeepHyper agent"), ("Worker 2", "own explore level"),
                                ("Worker N …", "same code, any machine")]):
        y = 130 + i * 62
        d.box(272, y, 176, 48, t, [s])
        d.arrow([(270, y + 24), (210, 226 if i == 0 else (240 if i == 1 else 254))], both=True)
    d.text(360, 318, "write own · read everyone's")

    d.box(520, 104, 214, 52, "1. Perturb the questions", ["typos, casing, filler, framing,", "wrong examples, temperature"])
    d.box(520, 176, 214, 52, "2. Target model", ["Ollama :11434 or vLLM :8000", "127.0.0.1 by default"], "navy")
    d.box(520, 248, 214, 52, "3. Judge each answer", ["exact code check first,", "LLM rubric otherwise"], "amber")
    d.box(520, 320, 214, 52, "4. Score in code", ["0 = fine, 1 = failed badly", "averaged over 6 questions"], "green")
    d.arrow([(448, 154), (518, 130)])
    for y in (156, 228, 300):
        d.arrow([(627, y), (627, y + 18)])
    d.arrow([(520, 346), (484, 346), (484, 396), (240, 396), (240, 272), (210, 272)])
    d.text(362, 390, "result written to the store")

    # checking phase, to the right
    d.group(790, 80, 282, 330, "Checking phase (after the search stops)", "green")
    steps = [("Held-out re-test", ["top settings on questions the", "search never saw; 3 graders, 95% ranges"]),
             ("Consistency", ["do the run's own numbers agree?", "vs Photon's public claims"]),
             ("Fix and retest", ["harmless system prompt, before", "vs after, fixed vs broke"]),
             ("Results page", ["report.html: numbers only,", "plain words"])]
    for i, (t, s) in enumerate(steps):
        y = 108 + i * 68
        d.box(806, y, 250, 56, t, s)
        if i:
            d.arrow([(931, y - 12), (931, y - 2)])
    d.text(931, 400, "results/<run>/ · aggregate numbers only", color=GREEN, weight=600)
    d.arrow([(118, 394), (118, 440), (931, 440), (931, 412)])
    d.text(126, 432, "stop", anchor="start")

    # raw text stays local
    d.box(806, 6, 250, 60, "runs/", ["raw questions and answers, never shared;", "gitignored, stays on your machine"], "rose")
    d.arrow([(734, 202), (770, 202), (770, 36), (804, 36)], dashed=True)
    d.save("lab_architecture")


def multi_machine():
    d = D(760, 274)
    d.group(8, 8, 400, 260, "GPU workstation (Byron's PC: Linux, 16 GB NVIDIA)", "navy")
    d.box(28, 38, 170, 50, "vLLM target", ["127.0.0.1:8000"], "plain")
    d.box(218, 38, 170, 50, "vLLM judge", ["127.0.0.1:8001"], "plain")
    d.box(28, 110, 170, 62, "Workers", ["prlab launch (head)", "creates the campaign"], "plain")
    d.box(218, 104, 170, 76, "Redis store :6380", ["loopback + Tailscale only", "password required"], "green", shape="cyl")
    d.arrow([(113, 110), (113, 90)])
    d.arrow([(198, 141), (216, 141)], both=True)
    d.box(28, 196, 360, 60, "Head writes the final report", ["waits for every machine's attempts (max 15 min for crashed ones),",
                                                           "then held-out re-test, consistency, page"], "gray")
    d.group(500, 8, 252, 260, "Mac (optional, joins later)", "amber")
    d.box(520, 38, 212, 50, "Local Ollama models", ["127.0.0.1:11434 · never shared"], "plain")
    d.box(520, 110, 212, 62, "Workers", ["prlab launch (joiner)", "same task file, head's split"], "plain")
    d.arrow([(626, 110), (626, 90)])
    d.arrow([(518, 141), (390, 141)], both=True, color=GREEN)
    d.text(454, 133, "Tailscale only")
    d.text(454, 162, "LAN / internet", color=ROSE)
    d.text(454, 176, "addresses refused", color=ROSE)
    d.box(520, 196, 212, 60, "prlab stop", ["sets the shared stop flag:", "every worker everywhere stops"], "rose")
    d.save("lab_multimachine")


def judge_flow():
    d = D(800, 300)
    d.box(10, 120, 130, 56, "Model's answer", ["wrapped in <answer>"], "navy")
    d.box(166, 84, 236, 128, "Exact check certain?", ["reference answer, or a", "rule provably broken"], "amber",
          shape="diamond")
    d.arrow([(140, 148), (164, 148)])
    d.box(430, 14, 180, 60, "Code decides", ["right / wrong is exact"], "green")
    d.arrow([(284, 84), (284, 44), (428, 44)], "yes", (292, 66), anchor="start")
    d.box(430, 220, 180, 70, "LLM judge fills a rubric", ["refusal · on topic ·", "correctness 1–5 · rules 1–5"], "plain")
    d.arrow([(284, 212), (284, 255), (428, 255)], "no", (292, 238), anchor="start")
    d.box(630, 118, 164, 64, "Code computes", ["quality = (1−refused)", "× (c + i − 2) / 8"], "green")
    d.arrow([(610, 44), (712, 44), (712, 116)])
    d.arrow([(610, 255), (712, 255), (712, 184)])
    d.text(704, 222, "search score = 1 − quality", color=GREEN, anchor="end", weight=700)
    d.text(10, 236, "Afterwards, a second judge from a", anchor="start")
    d.text(10, 250, "different model family re-grades", anchor="start")
    d.text(10, 264, "the top results on held-out questions.", anchor="start")
    d.save("lab_judge")


def photon_vs_lab():
    d = D(820, 150)
    names = [("Catalog", "published tests first"), ("Search", "explore + exploit"),
             ("Try", "on a model"), ("Score", "how much worse?"), ("Share + stop", "one store, plateau ends it")]
    for i, (t, s) in enumerate(names):
        x = 10 + i * 162
        d.box(x, 10, 148, 64, t, [s], "plain")
        if i:
            d.arrow([(x - 14, 42), (x - 1, 42)])
    d.box(10, 90, 391, 52, "Photon: jailbreak attacks", ["1,920 GPUs on Frontier · ~60,000 prompts/hour (ORNL claim)"],
          "plain", fs=12)
    d.box(417, 90, 391, 52, "Lab: harmless conditions only", ["your own computer · 54–221 attempts/hour (measured, Mac)"],
          "plain", fs=12)
    d.save("lab_vs_photon")


def security():
    # Figure 20. The trust boundary on the left, what lies outside it on the right.
    d = D(1080, 264)
    d.group(8, 6, 744, 252, "Your machine (trust boundary)", "navy")
    d.box(18, 36, 192, 56, "Model servers", ["Ollama :11434, vLLM :8000/:8001", "127.0.0.1 by default"], "plain")
    d.box(18, 110, 192, 56, "prlab workers", ["check_endpoint + check_model", "before every client"], "plain")
    d.arrow([(113, 110), (113, 94)])
    d.box(236, 32, 170, 50, "runs/", ["raw prompts + answers", "gitignored, never shared"], "rose")
    d.box(236, 92, 170, 50, "results/<run>/", ["aggregate numbers only", "(rates, scores, ranges)"], "green")
    d.box(236, 152, 170, 58, "Redis store :6380", ["password, admin cmds off,", "bound to 127.0.0.1"], "green", shape="cyl")
    d.arrow([(210, 126), (234, 60)])
    d.arrow([(210, 140), (234, 118)])
    d.arrow([(210, 156), (222, 156), (222, 181), (234, 181)], both=True)
    d.box(18, 222, 388, 28, "+ its Tailscale address (100.64.0.0/10), only with --tailnet", [], "amber", fs=12)
    d.arrow([(321, 210), (321, 220)], dashed=True)
    d.box(444, 32, 292, 182, "Refused in code (safety.py)", [
        "public hosts and cloud APIs as models",
        "Ollama ':cloud' models", "(the URL is local, the model runs hosted)",
        "LAN model hosts, unless allow_private: true", "for your own LAN or Docker network",
        "Redis on another machine, unless it is", "a Tailscale address and has a password"], "rose")
    d.group(784, 6, 288, 112, "Other machine on the tailnet (optional)", "plain", dashed=True)
    d.text(928, 62, "runs its own local models;")
    d.text(928, 78, "shares only the store")
    d.arrow([(408, 236), (770, 236), (770, 90), (782, 90)], color=AMBER, both=True)
    d.group(784, 130, 288, 128, "Never allowed", "rose", dashed=True)
    d.text(928, 180, "LAN or internet access to Redis")
    d.text(928, 196, "or the models, third-party APIs")
    d.text(928, 212, "as targets, raw text in results/")
    d.save("lab_security")

def loop_short():
    # Figure 4. Five steps in a row, the repeat arc above, the hand-over below the last step.
    # Narrow enough (796 px) for the caption to sit beside it.
    d = D(797, 164)
    d.name = "res_loop"
    steps = [("1  Seed", ["start from attacks", "in published papers"]),
             ("2  Pick settings", ["explore new areas,", "exploit good ones"]),
             ("3  Try", ["run them on the", "model under test"]),
             ("4  Score", ["how much worse", "did the model do?"]),
             ("5  Share", ["write the result", "where every agent", "sees it"])]
    for i, (t, sub) in enumerate(steps):
        x = 1 + i * 162
        d.box(x, 30, 148, 64, t, sub, "amber" if i == 0 else "plain")
        if i:
            d.arrow([(x - 14, 62), (x - 2, 62)])
    d.arrow([(723, 30), (723, 12), (237, 12), (237, 28)])
    d.text(480, 16, "repeat steps 2 to 5")
    d.arrow([(723, 94), (723, 116)])
    d.text(715, 110, "no further degradation", anchor="end")
    d.box(509, 116, 287, 46, "6  Hand over", ["the most effective settings, for fixing"], "green")
    d.save("res_loop")


def concept():
    # Figure 5, the research report's 3.2 flowchart (left to right), on a three-row grid so no
    # line crosses a box or a label.
    d = D(1080, 420)
    d.name = "res_concept"
    W, H = 176, 62
    X = [6, 222, 438, 654, 870]
    A, B, C = 30, 196, 340
    cx = [x + W / 2 for x in X]
    d.box(X[0], A, W, H, "Attack catalog", ["published literature"], "amber")
    d.box(X[1], A, W, H, "Seeding", ["of attack settings"])
    d.box(X[2], A, W, H, "Search space", ["of attack parameters"])
    d.box(X[3], A, W, H, "DeepHyper search")
    d.box(X[4], A, W, H, "Decentralized attack", ["agents, async, multi-node"])
    for i in range(4):
        d.arrow([(X[i] + W, A + H / 2), (X[i + 1] - 2, A + H / 2)])
    d.box(X[4], B, W, H, "Target AI model")
    d.box(X[3], B, W, H, "Opaque evaluation", ["apply settings,", "score degradation"])
    d.box(X[2], B, W, H, "Degradation signal", ["success score"])
    d.box(X[1], B - 12, W, H + 24, "No further", ["degradation?"], shape="diamond")
    d.box(X[0], B, W, H, "Effective attack", ["settings"])
    d.box(X[0], C, W, H, "Model developers", ["remediation"], "green")
    d.box(X[2], C, W, H, "Shared results", ["agents read and write"], "green")
    d.arrow([(X[4], B + H / 2), (X[3] + W + 2, B + H / 2)])            # target -> evaluation
    d.arrow([(cx[4] - 40, A + H), (cx[4] - 40, 140), (cx[3] + 40, 140), (cx[3] + 40, B - 2)])  # agents -> eval
    d.arrow([(X[3], B + H / 2), (X[2] + W + 2, B + H / 2)])            # evaluation -> signal
    d.arrow([(X[2], B + H / 2), (X[1] + W - 2, B + H / 2)])            # signal -> stop?
    d.arrow([(cx[2], B + H), (cx[2], C - 2)])                          # signal -> store
    d.arrow([(X[2] + W, C + H / 2), (1068, C + H / 2), (1068, A + H / 2 + 14), (X[4] + W + 2, A + H / 2 + 14)])
    d.arrow([(cx[1], B - 12), (cx[1], 120), (cx[3] - 40, 120), (cx[3] - 40, A + H + 2)])  # no -> DeepHyper
    d.text((cx[1] + cx[3]) / 2 - 20, 114, "no: explore and exploit")
    d.arrow([(X[1], B + H / 2), (X[0] + W + 2, B + H / 2)])
    d.text(X[1] - 20, B + H / 2 - 7, "yes")
    d.arrow([(cx[0], B + H), (cx[0], C - 2)])
    d.save("res_concept")


def sequence():
    # Figure 6, the research report's sequence diagram. Labels sit on a white halo, so the
    # lifelines they pass over never run through the text.
    d = D(1000, 470)
    d.name = "res_sequence"
    xs = [100, 300, 500, 700, 900]
    names = ["Attack catalog", "Attack agents", "Shared results", "Target model", "Scoring function"]
    for name, x in zip(names, xs):
        d.arrow([(x, 54), (x, 462)], dashed=True, color=FRAME, head=False)
        d.box(x - 82, 8, 164, 46, name, [], "amber" if x == 100 else ("green" if x == 500 else "plain"))

    def msg(x1, x2, y, t):
        d.arrow([(x1, y), (x2 - 3 if x2 > x1 else x2 + 3, y)])
        d.text((x1 + x2) / 2, y - 7, t)

    def selfmsg(y, t):
        d.arrow([(300, y), (336, y), (336, y + 18), (303, y + 18)])
        d.text(346, y + 13, t, anchor="start")

    msg(100, 300, 82, "Seed with published attack settings")
    d.raw(f'<rect x="196" y="100" width="788" height="304" rx="3" fill="none" stroke="{LINE}" stroke-width="1"/>')
    d.text(206, 118, "LOOP  until no further observed degradation", anchor="start", color=INK, weight=600)
    msg(300, 700, 146, "Evaluate a parameter configuration")
    msg(700, 900, 178, "Model response")
    msg(900, 500, 210, "Record configuration and score")
    msg(500, 300, 242, "Other agents see new results")
    d.raw(f'<rect x="216" y="262" width="368" height="128" rx="3" fill="none" stroke="{LINE}" stroke-width="1"/>')
    d.text(226, 280, "ALT  promising region", anchor="start", color=INK, weight=600)
    selfmsg(290, "Exploit: search nearby settings")
    d.raw(f'<line x1="216" y1="326" x2="584" y2="326" stroke="{LINE}" stroke-dasharray="4 3"/>')
    d.text(226, 344, "ELSE  uncertain or new region", anchor="start", color=INK, weight=600)
    selfmsg(354, "Explore: try new settings")
    selfmsg(424, "Emit the most effective settings")
    d.save("res_sequence")


def blueprint():
    # Figure 8, the research report's 10.1 component blueprint (left to right). Every edge has its
    # own lane, so no line crosses a box or a label.
    d = D(1080, 468)
    d.name = "res_blueprint"
    d.group(8, 176, 146, 104, "Launcher")
    d.box(18, 206, 126, 62, "Job launcher", ["Slurm sbatch", "or local mpirun"])
    d.group(176, 20, 560, 442, "Agent i  (one MPI rank, repeated N times)")
    B0, C0, BW = 200, 530, 190
    d.box(B0, 62, BW, 66, "BO searcher", ["CBO subclass, kappa_i ~ Exp,", "periodic decay, RF/ET surrogate"])
    d.box(C0, 62, BW, 66, "Serial evaluator", ["one job in flight"])
    d.box(B0, 200, BW, 52, "Stopper", ["per-turn early discard"])
    d.box(C0, 194, BW, 64, "Attack plugin interface", ["family + knobs", "→ conversation plan"])
    d.box(B0, 318, BW, 54, "Judge / scorer", ["graded score per behavior"])
    d.group(790, 20, 282, 260, "SharedState")
    d.box(806, 42, 250, 60, "Seed catalog", ["published-method configs", "as initial points"], "amber", shape="cyl")
    d.box(806, 128, 250, 58, "Redis", ["jobs, results, search_id, stop flag"], "green", shape="cyl")
    d.box(806, 230, 250, 38, "Stop controller callback")
    d.group(790, 292, 282, 170, "Local model servers (per GPU or GPU group)")
    d.box(806, 322, 250, 38, "Attacker model server", ["optional"], fs=12)
    d.box(806, 368, 250, 38, "Target model server", ["self-owned"], fs=12)
    d.box(806, 414, 250, 38, "Judge model server", ["or classifier"], fs=12)
    d.arrow([(154, 236), (174, 236)])                                              # launcher -> agent
    d.arrow([(806, 60), (764, 60), (764, 48), (295, 48), (295, 60)])               # catalog -> searcher
    d.arrow([(390, 84), (528, 84)])
    d.text(460, 78, "ask")
    d.arrow([(390, 110), (528, 110)], both=True)
    d.text(460, 104, "tell local + others")
    d.arrow([(625, 128), (625, 192)])                                              # evaluator -> plugin
    d.arrow([(530, 122), (470, 122), (470, 226), (392, 226)])                       # record steps
    d.text(462, 174, "record steps", anchor="end")
    d.arrow([(720, 92), (776, 92), (776, 157), (804, 157)], both=True)              # evaluator <-> redis
    d.text(931, 117, "write own / read others", anchor="middle")
    d.arrow([(720, 212), (764, 212), (764, 341), (804, 341)])                       # plugin -> attacker
    d.arrow([(720, 240), (750, 240), (750, 380), (804, 380)])                       # plugin -> target
    d.arrow([(806, 396), (295, 396), (295, 374)])                                   # target -> judge
    d.arrow([(240, 372), (240, 433), (804, 433)])                                   # judge -> judge model
    d.arrow([(390, 340), (500, 340), (500, 146), (545, 146), (545, 130)])           # objective -> evaluator
    d.text(508, 290, "objective +", anchor="start")
    d.text(508, 304, "metadata", anchor="start")
    d.arrow([(900, 186), (900, 228)])
    d.text(892, 204, "global best,", anchor="end")
    d.text(892, 218, "plateau check", anchor="end")
    d.arrow([(1000, 230), (1000, 188)])
    d.text(1006, 214, "set stop flag", anchor="start")
    d.save("res_blueprint")


def frontier():
    # Figure 9, the research report's 5.2 Frontier deployment (top to bottom).
    d = D(730, 620)
    d.name = "res_frontier"
    d.group(6, 6, 718, 546, "Slurm allocation, about 480 nodes")
    d.box(250, 36, 230, 58, "Catalog seeds", ["published-method defaults", "as initial points"], "amber")
    d.group(24, 116, 682, 320, "Node i  (×480)")
    d.box(50, 150, 214, 56, "Local model server", ["vLLM or ROCm equivalent"])
    d.group(38, 232, 654, 190, "MPI ranks on node  (×4 or ×8)", right=True)
    d.box(404, 262, 214, 58, "Agent: CBO / ADBO", ["kappa_i ~ Exp, RF/ET, UCB"])
    d.box(404, 362, 214, 46, "Serial evaluator")
    d.box(222, 262, 130, 46, "Judge / scorer")
    d.box(56, 356, 150, 54, "Attack plugin", ["family + knobs"])
    d.arrow([(440, 94), (440, 260)])                                    # catalog -> agent
    d.arrow([(460, 320), (460, 360)])
    d.text(452, 344, "ask config", anchor="end")
    d.arrow([(580, 320), (580, 360)], both=True)
    d.text(588, 344, "tell local + others", anchor="start")
    d.arrow([(404, 392), (208, 392)])                                   # evaluator -> plugin
    d.arrow([(100, 356), (100, 208)])                                   # plugin -> model server
    d.text(108, 330, "HTTP localhost", anchor="start")
    d.arrow([(240, 206), (240, 260)])                                   # model server -> judge
    d.arrow([(352, 285), (376, 285), (376, 376), (402, 376)])           # judge -> evaluator
    d.text(368, 344, "objective", anchor="end")
    d.box(404, 466, 214, 64, "Redis shared store", ["search_id, jobs,", "global best, stop flag"], "green", shape="cyl")
    d.arrow([(511, 408), (511, 464)], both=True)
    d.text(519, 452, "write own / read others", anchor="start")
    d.box(404, 570, 214, 46, "Stop callback", ["patience on global best"], fs=12)
    d.arrow([(450, 530), (450, 568)])
    d.arrow([(580, 570), (580, 532)])
    d.text(588, 560, "set flag", anchor="start")
    d.save("res_frontier")


def ornl_map():
    d = D(790, 470)
    c1, c2, c3, w1, w2, w3 = 20, 230, 420, 190, 170, 204
    d.group(10, 10, 624, 216, "Attack AI to harden it")
    d.box(c1, 40, w1, 52, "AMIGO, 2019–23", ["evasive malware samples", "plus retraining data"], fs=10.5)
    d.box(c1, 102, w1, 52, "Lantern, 2025", ["human-driven,", "one-off attacks"], fs=10.5)
    d.box(c1, 164, w1, 52, "DeepHyper", ["public hyperparameter", "search"], fs=10.5)
    d.box(c2, 164, w2, 52, "Photon, 2026", ["decentralized attack", "agents on Frontier"], "amber", fs=10.5)
    d.box(c3, 40, w3, 52, "Malware detectors", ["under test"], fs=10.5)
    d.box(c3, 128, w3, 52, "AI model under test", [], fs=10.5)
    d.arrow([(c1 + w1, 66), (c3, 66)])
    d.arrow([(c1 + w1, 128), (c3, 146)])
    d.arrow([(c1 + w1, 190), (c2, 190)])
    d.arrow([(c2 + w2, 190), (c3 + 40, 190), (c3 + 40, 180)])
    d.group(10, 246, 624, 214, "AI that defends")
    rows = [("AI/ML cyber range, 2021", ["repeatable product bake-offs"], "Commercial AI security tools"),
            ("Cyberwheel", ["RL defenders in", "simulated networks"], "Trained defense policy"),
            ("AI-PhyX", ["ML for distributed-", "energy security"], "Grid operators")]
    for i, (a, sub, b) in enumerate(rows):
        y = 276 + i * 62
        d.box(c1, y, w1, 52, a, sub, fs=10.5)
        d.box(c3, y, w3, 52, b, [], fs=10.5)
        d.arrow([(c1 + w1, y + 26), (c3, y + 26)])
    d.box(652, 128, 132, 52, "PETINA", ["differential-privacy", "library"], fs=10.5)
    d.arrow([(652, 154), (c3 + w3 + 2, 154)], dashed=True)
    d.save("res_ornl")


for f in (lab_architecture, multi_machine, judge_flow, photon_vs_lab, security,
          loop_short, concept, sequence, blueprint, frontier, ornl_map):
    f()
print("diagrams written to", OUT)
