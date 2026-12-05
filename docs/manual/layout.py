"""Layout pass for the widescreen report: manual.html in, _layout.html out. Content is untouched.

- Runs of prose (p, ul, ol, h3) between wide blocks go into two columns when long enough,
  or a readable single column when short. An h3 that directly introduces a wide block
  (a table or figure) stays with that block at full width.
- Figures narrower than ~8.3 in get the caption beside them; wider ones get it below.
- Evidence labels get a class for their kind, so they render as colored pills.
- Inline image widths are dropped; CSS sizes images from their own dimensions.
"""
import re
import sys
from pathlib import Path

src, out = sys.argv[1:3]
here = Path(src).resolve().parent
html = Path(src).read_text()

head, rest = html.split("<body>", 1)
body, tail = rest.rsplit("</body>", 1)

FLOW = {"p", "ul", "ol", "h3"}
LONG = 500  # characters of text above which a run of prose is set in two columns


def blocks(text):
    """Split body into top-level blocks: each starts with a tag at column 0."""
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"<([a-z0-9]+)", line)
        if not m:
            out.append((None, line)); i += 1; continue
        tag = m.group(1)
        if line.rstrip().endswith("/>"):
            out.append((tag, line)); i += 1; continue
        depth, j = 0, i
        while j < len(lines):  # end at the line where this tag's nesting returns to zero
            depth += len(re.findall(rf"<{tag}[\s>]", lines[j])) - lines[j].count(f"</{tag}>")
            if depth <= 0:
                break
            j += 1
        out.append((tag, "\n".join(lines[i:j + 1]))); i = j + 1
    return out


def text_len(chunk):
    return len(re.sub(r"<[^>]+>", "", chunk))


def svg_width_in(src_attr):
    p = here / src_attr
    if not p.exists() or p.suffix != ".svg":
        return 99
    m = re.search(r'<svg[^>]*\swidth="([\d.]+)(pt|px)?"', p.read_text()[:3000])
    if not m:
        return 99
    v, unit = float(m.group(1)), m.group(2) or "px"
    return v / 72 if unit == "pt" else v / 96


SIDE = (8.3, 6.25)    # max image width, height (in) when the caption sits beside it
WIDE = (11.43, 5.7)   # full text width, leaving room for a caption below
small = []


def svg_size(src_attr):
    t = (here / src_attr).read_text()[:3000]
    m = re.search(r'<svg[^>]*\swidth="([\d.]+)(pt|px)?"[^>]*\sheight="([\d.]+)(pt|px)?"', t)
    k = 72 if m.group(2) == "pt" else 96
    return float(m.group(1)) / k, float(m.group(3)) / k


def figure(chunk):
    if 'class="photo-fig"' in chunk:
        return chunk.replace("<figure>", '<figure class="photo">', 1)
    chunk = re.sub(r'(<img [^>]*?)\s*style="[^"]*"', r"\1", chunk)
    srcs = re.findall(r'<img src="([^"]+)"', chunk)
    side = 'class="stat"' in chunk or (len(srcs) == 1 and svg_width_in(srcs[0]) <= SIDE[0])
    box = SIDE if side else WIDE
    for src in srcs:
        w, h = svg_size(src)
        per = 1 if len(srcs) == 1 else 0.48
        scale = min(1, box[0] * per / w, box[1] / h)
        if scale < 0.97:
            small.append(f"{src}: shown at {scale:.0%} of its drawn size")
        chunk = chunk.replace(f'<img src="{src}">', f'<img src="{src}" style="width:{w*scale:.2f}in">')
    return chunk.replace("<figure>", f'<figure class="{"side" if side else "wide"}">', 1)


def flush(run, nxt_wide, out):
    if not run:
        return
    trailing = []
    while run and run[-1][0] == "h3" and nxt_wide:
        trailing.insert(0, run.pop())
    if run:
        chunk = "\n".join(c for _, c in run)
        cls = "cols" if text_len(chunk) > LONG else "narrow"
        out.append(f'<div class="{cls}">\n{chunk}\n</div>')
    out.extend(c for _, c in trailing)


result, run = [], []
for tag, chunk in blocks(body):
    if tag is None:
        if chunk.strip():
            flush(run, False, result); run = []
            result.append(chunk)
        continue
    if tag in FLOW:
        run.append((tag, chunk)); continue
    flush(run, tag in {"figure", "table", "pre", "div"}, result); run = []
    result.append(figure(chunk) if tag == "figure" else chunk)
flush(run, False, result)

body = "\n".join(result)
body = re.sub(r'<span class="ev">([^<]*)</span>',
              lambda m: f'<span class="ev {m.group(1).split(",")[0].split()[0].lower()}">{m.group(1)}</span>', body)
body = re.sub(r'(<span class="ev[^"]*">[^<]*</span>)([.,;:)])', r'<span class="nw">\1\2</span>', body)
# Tag each part opener and each numbered section with its part, so every part carries its own color.
part = [0]
def tag_part(m):
    if m.group(0).startswith("<section"):
        part[0] += 1
        return f'<section class="part" data-part="{part[0]}">'
    return f'<h2 data-part="{part[0]}" '
body = re.sub(r'<div class="p">Part (\d)', r'<div class="p" data-part="\1">Part \1', body)
body = re.sub(r'<section class="part">|<h2 (?=id="p\d+"><span class="num">)', tag_part, body)
import os
if os.environ.get("PHOTON_THEME", "light") != "dark":
    head = head.replace('<link rel="stylesheet" href="style.css">',
                        '<link rel="stylesheet" href="style.css">\n<link rel="stylesheet" href="report.css">')
if os.environ.get("PHOTON_THEME") == "dark":  # dark charts and diagrams, dark stylesheet on top
    body = re.sub(r'src="img/((?:ch|lab|res)_[^"]+)"', r'src="img/dark/\1"', body)
    head = head.replace('<link rel="stylesheet" href="style.css">',
                        '<link rel="stylesheet" href="style.css">\n<link rel="stylesheet" href="dark.css">')
Path(out).write_text(head + "<body>" + body + "</body>" + tail)
for line in small:
    print("  scaled:", line)
