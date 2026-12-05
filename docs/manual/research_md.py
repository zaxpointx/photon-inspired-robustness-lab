"""Build the Photon research record: the full research package and the judge research, whole, as one HTML document.

The package is the project's source of truth for the Photon research, so it goes in whole:
every section, table, code block and source. Only three things change on the way in:
- each report title starts a new page and is listed in the contents,
- the five Mermaid diagrams are replaced by the redrawn diagrams used in Parts 1 to 3,
- every URL becomes a live link, and evidence tags ([KNOWN: ...]) get the report's label style.

Run: python3 research_md.py out.html full-research.md judge-research.md   (build.sh does this)
"""
import html
import re
import sys
from pathlib import Path

import os
out, *srcs = sys.argv[1:]
lines = []
for src in srcs:
    lines += Path(src).expanduser().read_text().split("\n") + [""]
IMG = "img/dark/" if os.environ.get("PHOTON_THEME", "light") == "dark" else "img/"

# Mermaid blocks in document order -> redrawn diagrams and captions.
DIAGRAMS = [
    ("img/res_blueprint.svg", "Component blueprint (dossier 10.1), redrawn; the same as Figure 8."),
    ("img/res_frontier.svg", "Reconstructed components on Frontier (puzzle 5.2), redrawn; the same as Figure 9."),
    ("img/res_concept.svg", "Conceptual architecture (engineering report 3.2), redrawn; the same as Figure 5."),
    ("img/res_sequence.svg", "The loop as a sequence (engineering report 4.6), redrawn; the same as Figure 6."),
    ("img/res_ornl.svg", "How the ORNL pieces fit (engineering report 10.6), redrawn; the same as Figure 14."),
]
# Short titles (one line, so the contents can find their pages); the full title follows underneath.
SHORT = [("Deep Research Dossier", "Deep research dossier"),
         ("Puzzle Analysis", "Puzzle analysis"),
         ("Engineering Report", "Engineering report"),
         ("judge research", "Judge and scaling research")]
toc = []
preamble = []

URL = r"https?://[^\s<>|)\]]+[^\s<>|)\].,;:'\"]"


def inline(t):
    """Markdown inline -> HTML. Code spans are protected first."""
    codes = []

    def keep(m):
        codes.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00{len(codes) - 1}\x00"

    t = re.sub(r"`([^`]+)`", keep, t)
    links = []

    def keep_link(m):
        text, href = m.group(1), m.group(2)
        links.append(f'<a href="{html.escape(href, quote=True)}">{inline_plain(text)}</a>')
        return f"\x01{len(links) - 1}\x01"

    t = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", keep_link, t)
    t = html.escape(t, quote=False)
    t = re.sub(URL, lambda m: f'<a href="{m.group(0)}">{m.group(0)}</a>', t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![*\w])\*([^*\s][^*]*?)\*(?![*\w])", r"<i>\1</i>", t)
    t = re.sub(r"\[(KNOWN|INFERRED|UNKNOWN)([^\]]*)\]",
               lambda m: f'<span class="tag {m.group(1).lower()}">{m.group(1)}{m.group(2)}</span>', t)
    t = re.sub(r"\x01(\d+)\x01", lambda m: links[int(m.group(1))], t)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], t)


def inline_plain(t):
    t = html.escape(t, quote=False)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)


def table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], cells[2:]
    out = ['<table class="rec">', "  <tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>"]
    out += ["  <tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body]
    out.append("</table>")
    return "\n".join(out)


def listing(block):
    """Nested lists from indented '-', '*' or '1.' items. Continuation lines join the item."""
    items = []  # (indent, ordered, text)
    for ln in block:
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", ln)
        if m:
            items.append([len(m.group(1)), m.group(2)[0].isdigit(), m.group(3)])
        else:
            items[-1][2] += " " + ln.strip()
    out, stack = [], []
    for ind, ordered, text in items:
        while stack and ind < stack[-1][0]:
            out.append(f"</li></{stack.pop()[1]}>")
        if stack and ind == stack[-1][0]:
            out.append("</li>")
        if not stack or ind > stack[-1][0]:
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>")
            stack.append((ind, tag))
        out.append(f"<li>{inline(text)}")
    while stack:
        out.append(f"</li></{stack.pop()[1]}>")
    return "".join(out)


parts, i, diagram, report = [], 0, 0, -1
para = []


def flush_para():
    global para
    if para:
        parts.append(f"<p>{inline(' '.join(s.strip() for s in para))}</p>")
        para = []


while i < len(lines):
    ln = lines[i]
    if ln.startswith("```"):
        flush_para()
        lang = ln[3:].strip()
        j = i + 1
        while not lines[j].startswith("```"):
            j += 1
        body = lines[i + 1:j]
        if lang == "mermaid":
            img, cap = DIAGRAMS[diagram]
            diagram += 1
            parts.append(f'<figure>\n  <img src="{img.replace("img/", IMG)}">\n  <figcaption>{cap}</figcaption>\n</figure>')
        else:
            parts.append("<pre>" + html.escape("\n".join(body)) + "</pre>")
        i = j + 1
        continue
    if re.match(r"^#{1,4} ", ln):
        flush_para()
        level = len(ln.split(" ")[0])
        text = ln[level + 1:].strip()
        if level == 1:
            if "Full Research Package" in text:
                i += 1
                continue
            if not toc:
                preamble[:] = parts[:]
                parts.clear()
            short = next(b for a, b in SHORT if a in text)
            k = len(toc) + 1
            toc.append((k, short))
            parts.append(f'<h1 id="p{k}" class="plain appx">{short}</h1>')
            parts.append(f'<p class="orig">{inline(text)}</p>')
        elif level == 2:
            parts.append(f'<h2 class="rec">{inline(text)}</h2>')
        else:
            parts.append(f"<h3>{inline(text)}</h3>")
        i += 1
        continue
    if ln.strip() == "---":
        flush_para(); i += 1; continue
    if ln.startswith("|"):
        flush_para()
        j = i
        while j < len(lines) and lines[j].startswith("|"):
            j += 1
        parts.append(table(lines[i:j]))
        i = j
        continue
    if re.match(r"^\s*([-*]|\d+\.)\s+", ln):
        flush_para()
        j = i + 1
        while j < len(lines) and lines[j].strip() and not lines[j].startswith(("#", "|", "```")):
            j += 1
        tag_block = listing(lines[i:j])
        parts.append(tag_block)
        i = j
        continue
    if not ln.strip():
        flush_para(); i += 1; continue
    para.append(ln)
    i += 1
flush_para()

assert diagram == len(DIAGRAMS), f"expected {len(DIAGRAMS)} diagrams, found {diagram}"
cover = """<section class="cover research">
  <div class="photo"></div>
  <div class="credit">Frontier at ORNL. Photo: ORNL/OLCF, CC BY 2.0, via Wikimedia Commons</div>
  <div class="top">
    <div class="kicker">Companion to the project report</div>
    <h1>The Photon<br>research record</h1>
    <div class="sub">Every finding, source and open question from the Photon research, in full. The project report summarizes this; this is the evidence behind it.</div>
  </div>
  <div class="bottom">
    <div class="meta">
      <div><span>Author</span>Cayden Wilson</div>
      <div><span>Date</span>December 2026</div>
      <div><span>Version</span>v1.0</div>
    </div>
    <div class="fine">Compiled from public sources only. Not affiliated with or endorsed by ORNL, CAISER or the U.S. Department of Energy. Reproduced whole from the research files of 3 December 2026; only the diagrams are redrawn and the links made live. Contains no jailbreak prompts, attack templates or attack code.</div>
  </div>
</section>"""
entries = "\n".join(f'    <div class="e"><span>{t}</span><span>@p{k}</span></div>' for k, t in toc)
contents = f"""<section class="rec-contents">
  <h1 class="plain">Contents</h1>
  <div class="toc">
{entries}
  </div>
  <h2>How to read this</h2>
  {chr(10).join(preamble)}
  <p>This record holds four research documents exactly as written. The first three were produced together and overlap on purpose: the dossier collects the evidence, the puzzle analysis reconstructs the design from comparable systems, and the engineering report states the resulting model plainly. The fourth adds the judge, scaling and ORNL research done afterwards.</p>
  <p>Evidence tags in brackets mean what they do in the report: <span class="tag known">KNOWN</span> a public source states it, <span class="tag inferred">INFERRED</span> reasoning from public evidence, <span class="tag unknown">UNKNOWN</span> nothing public answers it. Every web address is a live link.</p>
</section>"""
doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>The Photon research record</title>
<link rel="stylesheet" href="style.css">
{'<link rel="stylesheet" href="dark.css">' if IMG == "img/dark/" else '<link rel="stylesheet" href="report.css">'}
</head>
<body class="record">
{cover}
{contents}
<div class="rec-body">
{chr(10).join(parts)}
</div>
</body>
</html>
"""
Path(out).write_text(doc)
print(f"research record: {len(parts)} blocks, {diagram} diagrams, {len(toc)} documents")
