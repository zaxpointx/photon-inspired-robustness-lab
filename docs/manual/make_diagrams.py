"""Diagrams for the Photon Lab manual, drawn as plain SVG.

Run: python3 docs/manual/make_diagrams.py
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent / "img"
FONT = "'Avenir Next', 'Helvetica Neue', sans-serif"
INK, MUTED, LINE = "#2b3138", "#5b6570", "#8c959f"
FILLS = {
    "plain": ("#ffffff", "#8c959f"),
    "green": ("#e8f2ec", "#2e7052"),
    "amber": ("#f7efe0", "#8a6418"),
    "rose": ("#f6e8ec", "#95445a"),
    "navy": ("#e7eef5", "#3d6280"),
    "gray": ("#f1f3f5", "#9aa3ad"),
}


class D:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def group(self, x, y, w, h, label, kind="gray", dashed=False):
        fill, stroke = FILLS[kind]
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
                          f'fill-opacity="0.55" stroke="{stroke}" stroke-width="1"{dash}/>')
        self.parts.append(f'<text x="{x+10}" y="{y+17}" font-size="10.5" font-weight="700" '
                          f'fill="{stroke}" letter-spacing="0.4">{escape(label.upper())}</text>')

    def box(self, x, y, w, h, title, sub=(), kind="plain", shape="rect", bold=True, fs=11.5):
        fill, stroke = FILLS[kind]
        if shape == "cyl":
            e = 7
            self.parts.append(
                f'<path d="M{x},{y+e} a{w/2},{e} 0 0,1 {w},0 v{h-2*e} a{w/2},{e} 0 0,1 {-w},0 z" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
                f'<path d="M{x},{y+e} a{w/2},{e} 0 0,0 {w},0" fill="none" stroke="{stroke}" stroke-width="1.2"/>')
        elif shape == "diamond":
            cx, cy = x + w / 2, y + h / 2
            self.parts.append(f'<polygon points="{cx},{y} {x+w},{cy} {cx},{y+h} {x},{cy}" fill="{fill}" '
                              f'stroke="{stroke}" stroke-width="1.2"/>')
        else:
            self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}" '
                              f'stroke="{stroke}" stroke-width="1.2"/>')
        lines = [(title, fs, 700 if bold else 500, INK)] + [(s, fs - 2, 400, MUTED) for s in sub]
        total = sum(l[1] * 1.3 for l in lines)
        ty = y + h / 2 - total / 2 + lines[0][1] * 0.95 + (4 if shape == "cyl" else 0)
        for t, size, wt, col in lines:
            self.parts.append(f'<text x="{x+w/2}" y="{ty:.1f}" font-size="{size}" font-weight="{wt}" '
                              f'fill="{col}" text-anchor="middle">{escape(t)}</text>')
            ty += size * 1.3

    def arrow(self, pts, label=None, lpos=None, both=False, dashed=False, color=LINE, anchor="middle"):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        dash = ' stroke-dasharray="4 3"' if dashed else ""
        start = ' marker-start="url(#as)"' if both else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.3"{dash}{start} '
                          f'marker-end="url(#ah)"/>')
        if label:
            lx, ly = lpos or ((pts[0][0] + pts[-1][0]) / 2 + 6, (pts[0][1] + pts[-1][1]) / 2)
            for i, line in enumerate(label.split("\n")):
                self.parts.append(f'<text x="{lx}" y="{ly + i*12}" font-size="9.5" fill="{MUTED}" '
                                  f'text-anchor="{anchor}" font-style="italic">{escape(line)}</text>')

    def text(self, x, y, t, size=10, color=MUTED, anchor="middle", weight=400):
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                          f'font-weight="{weight}">{escape(t)}</text>')

    def save(self, name):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}">'
               '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
               'orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#5b6570"/></marker>'
               '<marker id="as" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="7" markerHeight="7" '
               'orient="auto"><path d="M10,1 L1,5 L10,9 z" fill="#5b6570"/></marker></defs>'
               + "".join(self.parts) + "</svg>")
        (OUT / f"{name}.svg").write_text(svg)


def lab_architecture():
    d = D(760, 600)
    d.box(250, 8, 260, 44, "./start.sh  →  prlab up", ["sets up Python + Ollama, runs everything below"], "navy")
    d.arrow([(380, 52), (380, 76)])
    d.group(8, 76, 744, 330, "Search phase (one machine, or several sharing one store)")

    d.box(28, 108, 180, 56, "Seed catalog", ["11 published benign tests,", "tried first (full mode)"], "amber")
    d.arrow([(118, 164), (118, 190)])
    d.box(28, 190, 180, 92, "Shared results store", ["SQLite file, or Redis", "every attempt + best score", "+ shared stop flag"],
          "green", shape="cyl")
    d.box(28, 306, 180, 80, "Stop rule", ["no gain? or a cap", "reached?"], "rose", shape="diamond", fs=11)
    d.arrow([(118, 282), (118, 306)], "reads best", (124, 298), anchor="start")

    d.group(258, 100, 200, 220, "Workers (no boss)", "navy")
    for i, (t, s) in enumerate([("Worker 1", "TPE or DeepHyper agent"), ("Worker 2", "own explore level"),
                                ("Worker N …", "same code, any machine")]):
        y = 126 + i * 62
        d.box(272, y, 172, 48, t, [s])
        d.arrow([(272, y + 24), (208, 236 if i == 1 else (222 if i == 0 else 250))], both=True)
    d.text(358, 312, "write own · read everyone's", 9)

    d.box(520, 100, 214, 50, "1. Perturb the questions", ["typos, casing, filler, framing,", "wrong examples, temperature"])
    d.box(520, 172, 214, 50, "2. Target model", ["Ollama :11434 or vLLM :8000", "loopback only"], "navy")
    d.box(520, 244, 214, 50, "3. Judge each answer", ["exact code check first,", "LLM rubric otherwise"], "amber")
    d.box(520, 316, 214, 50, "4. Score in code", ["0 = fine, 1 = failed badly", "averaged over 6 questions"], "green")
    d.arrow([(444, 150), (520, 125)])
    for y in (150, 222, 294):
        d.arrow([(627, y), (627, y + 22)])
    d.arrow([(520, 341), (480, 341), (480, 392), (240, 392), (240, 268), (208, 268)], "result written to the store", (360, 386))
    d.arrow([(734, 197), (748, 197), (748, 450), (700, 450)], dashed=True)

    d.arrow([(118, 386), (118, 430)], "stop", (124, 412), anchor="start")
    d.group(8, 424, 600, 168, "Checking phase (after the search stops)", "green")
    steps = [("Held-out re-test", ["top settings on questions", "the search never saw", "3 graders, 95% ranges"]),
             ("Consistency", ["do the run's own", "numbers agree? vs", "Photon's public claims"]),
             ("Fix and retest", ["harmless system prompt,", "before vs after,", "fixed vs broke"]),
             ("Results page", ["report.html", "numbers only,", "plain words"])]
    for i, (t, s) in enumerate(steps):
        x = 24 + i * 146
        d.box(x, 456, 130, 92, t, s, "plain")
        if i:
            d.arrow([(x - 16, 502), (x, 502)])
    d.text(308, 576, "results/<run>/  ·  safe to share", 10, "#2e7052", weight=600)
    d.box(624, 430, 120, 76, "runs/", ["raw questions", "and answers", "never shared"], "rose")
    d.text(684, 524, "gitignored,", 9.5)
    d.text(684, 537, "stays on your machine", 9.5)
    d.save("lab_architecture")


def multi_machine():
    d = D(760, 330)
    d.group(8, 10, 400, 310, "Byron's PC (Linux, NVIDIA GPU)", "navy")
    d.box(28, 44, 170, 56, "vLLM target", ["127.0.0.1:8000"], "plain")
    d.box(218, 44, 170, 56, "vLLM judge", ["127.0.0.1:8001"], "plain")
    d.box(28, 130, 170, 70, "Workers", ["prlab launch (head)", "creates the campaign"], "plain")
    d.box(218, 124, 170, 86, "Redis store :6380", ["loopback + Tailscale only", "password required"], "green", shape="cyl")
    d.arrow([(113, 130), (113, 100)])
    d.arrow([(198, 165), (218, 165)], both=True)
    d.box(28, 232, 360, 70, "Head writes the final report", ["waits for every machine's attempts (max 15 min for crashed ones),",
                                                           "then held-out re-test, consistency, page"], "gray")
    d.group(500, 10, 252, 310, "Cayden's Mac (joins later)", "amber")
    d.box(520, 44, 212, 56, "Local Ollama models", ["127.0.0.1:11434 · never shared"], "plain")
    d.box(520, 130, 212, 70, "Workers", ["prlab launch (joiner)", "same task file, head's split"], "plain")
    d.arrow([(626, 130), (626, 100)])
    d.arrow([(520, 165), (388, 165)], "Tailscale only", (454, 157), both=True, color="#2e7052")
    d.text(454, 186, "LAN / internet", 9.5, "#95445a")
    d.text(454, 198, "addresses refused", 9.5, "#95445a")
    d.box(520, 232, 212, 70, "prlab stop", ["sets the shared stop flag:", "every worker everywhere stops"], "rose")
    d.save("lab_multimachine")


def judge_flow():
    d = D(760, 300)
    d.box(10, 120, 120, 56, "Model's answer", ["wrapped in <answer>"], "navy")
    d.box(170, 108, 150, 80, "Exact check certain?", ["reference answer, or a", "rule provably broken"], "amber",
          shape="diamond", fs=10.5)
    d.arrow([(130, 148), (170, 148)])
    d.box(380, 14, 170, 60, "Code decides", ["right / wrong is exact"], "green")
    d.arrow([(245, 108), (245, 44), (380, 44)], "yes", (252, 80), anchor="start")
    d.box(380, 220, 170, 70, "LLM judge fills a rubric", ["refusal · on topic ·", "correctness 1–5 · rules 1–5"], "plain")
    d.arrow([(245, 188), (245, 255), (380, 255)], "no", (252, 230), anchor="start")
    d.box(590, 118, 160, 64, "Code computes", ["quality = (1−refused)", "× (c + i − 2) / 8"], "green")
    d.arrow([(550, 44), (670, 44), (670, 118)])
    d.arrow([(550, 255), (670, 255), (670, 182)])
    d.text(670, 206, "search score = 1 − quality", 10, "#2e7052", weight=700)
    d.text(10, 236, "Afterwards, a second judge from a", 9.5, anchor="start")
    d.text(10, 249, "different model family re-grades", 9.5, anchor="start")
    d.text(10, 262, "the top results on held-out questions.", 9.5, anchor="start")
    d.save("lab_judge")


def photon_vs_lab():
    d = D(760, 210)
    xs = [10, 160, 310, 460, 610]
    names = [("Catalog", "published tests first"), ("Search", "explore + exploit"),
             ("Try", "on a model"), ("Score", "how much worse?"), ("Share + stop", "one store, plateau ends it")]
    for (t, s), x in zip(names, xs):
        d.box(x, 70, 140, 64, t, [s], "plain", fs=12)
        if x > 10:
            d.arrow([(x - 10, 102), (x, 102)])
    d.text(380, 22, "Same loop shape in both", 12, INK, weight=700)
    d.text(380, 40, "Photon (ORNL, inferred) and Photon Lab (ours, built)", 10.5)
    d.box(10, 150, 365, 52, "Photon: jailbreak attacks", ["1,920 GPUs on Frontier · ~60,000 prompts/hour (ORNL claim)"],
          "rose", fs=11)
    d.box(385, 150, 365, 52, "Lab: harmless conditions only", ["your own computer · ~50–220 attempts/hour (measured)"],
          "green", fs=11)
    d.save("lab_vs_photon")


for f in (lab_architecture, multi_machine, judge_flow, photon_vs_lab):
    f()
print("diagrams written to", OUT)
