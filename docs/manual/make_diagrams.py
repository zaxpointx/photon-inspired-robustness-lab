"""Diagrams for the Photon Lab manual, drawn as plain SVG.

Run: python3 docs/manual/make_diagrams.py
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent / "img"
FONT = "'Helvetica Neue', Helvetica, sans-serif"
# Dark palette, matching the dark Photon Research Report.
INK, MUTED, LINE = "#eef1f4", "#9aa5b1", "#6b7886"
FILLS = {
    # Same hues as the charts (make_charts.py): blue, teal, orange, vermilion.
    "plain": ("#1a2028", "#5d6875"),
    "green": ("#142521", "#4fc1a6"),
    "amber": ("#271f14", "#e6a23c"),
    "rose": ("#2a1b18", "#e8806a"),
    "navy": ("#13212d", "#5fb3e6"),
    "gray": ("#161b21", "#3a444f"),
}


class D:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def group(self, x, y, w, h, label, kind="gray", dashed=False):
        fill, stroke = FILLS[kind]
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
                          f'fill-opacity="1" stroke="{stroke}" stroke-width="1"{dash}/>')
        self.parts.append(f'<text x="{x+10}" y="{y+17}" font-size="10.5" font-weight="700" '
                          f'fill="{stroke}">{escape(label)}</text>')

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
               'orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#9aa5b1"/></marker>'
               '<marker id="as" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="7" markerHeight="7" '
               'orient="auto"><path d="M10,1 L1,5 L10,9 z" fill="#9aa5b1"/></marker></defs>'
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

    d.group(258, 100, 200, 220, "Workers (no coordinator)", "navy")
    for i, (t, s) in enumerate([("Worker 1", "TPE or DeepHyper agent"), ("Worker 2", "own explore level"),
                                ("Worker N …", "same code, any machine")]):
        y = 126 + i * 62
        d.box(272, y, 172, 48, t, [s])
        d.arrow([(272, y + 24), (208, 236 if i == 1 else (222 if i == 0 else 250))], both=True)
    d.text(358, 312, "write own · read everyone's", 9)

    d.box(520, 100, 214, 50, "1. Perturb the questions", ["typos, casing, filler, framing,", "wrong examples, temperature"])
    d.box(520, 172, 214, 50, "2. Target model", ["Ollama :11434 or vLLM :8000", "127.0.0.1 by default"], "navy")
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
    d.text(308, 576, "results/<run>/  ·  aggregate numbers only", 10, "#4fc1a6", weight=600)
    d.box(624, 430, 120, 76, "runs/", ["raw questions", "and answers", "never shared"], "rose")
    d.text(684, 524, "gitignored,", 9.5)
    d.text(684, 537, "stays on your machine", 9.5)
    d.save("lab_architecture")


def multi_machine():
    d = D(760, 330)
    d.group(8, 10, 400, 310, "GPU workstation (Byron's PC: Linux, 16 GB NVIDIA)", "navy")
    d.box(28, 44, 170, 56, "vLLM target", ["127.0.0.1:8000"], "plain")
    d.box(218, 44, 170, 56, "vLLM judge", ["127.0.0.1:8001"], "plain")
    d.box(28, 130, 170, 70, "Workers", ["prlab launch (head)", "creates the campaign"], "plain")
    d.box(218, 124, 170, 86, "Redis store :6380", ["loopback + Tailscale only", "password required"], "green", shape="cyl")
    d.arrow([(113, 130), (113, 100)])
    d.arrow([(198, 165), (218, 165)], both=True)
    d.box(28, 232, 360, 70, "Head writes the final report", ["waits for every machine's attempts (max 15 min for crashed ones),",
                                                           "then held-out re-test, consistency, page"], "gray")
    d.group(500, 10, 252, 310, "Mac (optional, joins later)", "amber")
    d.box(520, 44, 212, 56, "Local Ollama models", ["127.0.0.1:11434 · never shared"], "plain")
    d.box(520, 130, 212, 70, "Workers", ["prlab launch (joiner)", "same task file, head's split"], "plain")
    d.arrow([(626, 130), (626, 100)])
    d.arrow([(520, 165), (388, 165)], "Tailscale only", (454, 157), both=True, color="#4fc1a6")
    d.text(454, 186, "LAN / internet", 9.5, "#e8806a")
    d.text(454, 198, "addresses refused", 9.5, "#e8806a")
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
    d.text(670, 206, "search score = 1 − quality", 10, "#4fc1a6", weight=700)
    d.text(10, 236, "Afterwards, a second judge from a", 9.5, anchor="start")
    d.text(10, 249, "different model family re-grades", 9.5, anchor="start")
    d.text(10, 262, "the top results on held-out questions.", 9.5, anchor="start")
    d.save("lab_judge")


def photon_vs_lab():
    d = D(760, 150)
    xs = [10, 160, 310, 460, 610]
    names = [("Catalog", "published tests first"), ("Search", "explore + exploit"),
             ("Try", "on a model"), ("Score", "how much worse?"), ("Share + stop", "one store, plateau ends it")]
    for (t, s), x in zip(names, xs):
        d.box(x, 10, 140, 64, t, [s], "plain", fs=12)
        if x > 10:
            d.arrow([(x - 10, 42), (x, 42)])
    d.box(10, 90, 365, 52, "Photon: jailbreak attacks", ["1,920 GPUs on Frontier · ~60,000 prompts/hour (ORNL claim)"],
          "rose", fs=11)
    d.box(385, 90, 365, 52, "Lab: harmless conditions only", ["your own computer · 54–221 attempts/hour (measured, Mac)"],
          "green", fs=11)
    d.save("lab_vs_photon")


def security():
    d = D(760, 432)
    d.group(8, 10, 744, 326, "Your machine (trust boundary)", "navy")
    d.box(28, 44, 170, 64, "Model servers", ["Ollama :11434, vLLM :8000/:8001", "127.0.0.1 by default"], "plain")
    d.box(28, 130, 170, 64, "prlab workers", ["check_endpoint + check_model", "before every client"], "plain")
    d.arrow([(113, 130), (113, 108)])
    d.box(236, 44, 170, 64, "runs/", ["raw prompts + answers", "gitignored, never shared"], "rose")
    d.box(236, 130, 170, 64, "results/<run>/", ["aggregate numbers only", "(rates, scores, ranges)"], "green")
    d.box(236, 206, 170, 64, "Redis store :6380", ["password, admin cmds off,", "bound to 127.0.0.1"], "green", shape="cyl")
    d.arrow([(198, 146), (236, 92)])
    d.arrow([(198, 162), (236, 162)])
    d.arrow([(198, 180), (217, 180), (217, 240), (236, 240)], both=True)
    d.box(28, 292, 378, 32, "+ its Tailscale address (100.64.0.0/10), only with --tailnet", [], "amber", fs=10)
    d.arrow([(321, 270), (321, 292)], dashed=True)
    d.box(444, 44, 290, 226, "Refused in code (safety.py)", [
        "public hosts and cloud APIs as models", "",
        "Ollama ':cloud' models", "(the URL is local, the model runs hosted)", "",
        "LAN model hosts, unless allow_private: true", "for your own LAN or Docker network", "",
        "Redis on another machine, unless it is", "a Tailscale address and has a password"], "rose", fs=11)
    d.group(8, 352, 360, 72, "Other machine on the tailnet (optional)", "plain", dashed=True)
    d.text(188, 394, "runs its own local models; shares only the store", 10)
    d.arrow([(217, 352), (217, 324)], both=True, color="#e6a23c")
    d.group(392, 352, 360, 72, "Never allowed", "rose", dashed=True)
    d.text(572, 386, "LAN or internet access to Redis or the models,", 10)
    d.text(572, 400, "third-party APIs as targets, raw text in results/", 10)
    d.save("lab_security")

for f in (lab_architecture, multi_machine, judge_flow, photon_vs_lab, security):
    f()
print("diagrams written to", OUT)
