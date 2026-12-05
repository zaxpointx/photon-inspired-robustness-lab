"""Page checks for the built report. Prints one line per problem page; prints nothing when clean.

- blank: a body page whose content ends above 70% of the text area, unless the next page
  starts a new part (a part may end short) or it is the last page.
- heading: a page whose last line of text is a heading (an orphaned heading).
- off-page: a word outside the page's text area (headers and page numbers excepted).
- split: a word broken across pages with a hyphen at the bottom of a page.
Run: python3 check_pages.py Photon-Lab-Manual.pdf manual.html
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

pdf, src = sys.argv[1:3]
html = Path(src).read_text()
headings = {re.sub(r"<[^>]+>", "", m).strip() for m in re.findall(r"<h[23][^>]*>(.*?)</h[23]>", html)}
headings |= {re.sub(r"^\d+", "", h).strip() for h in headings}

bbox = subprocess.run(["pdftotext", "-bbox", pdf, "-"], capture_output=True, text=True).stdout
pages = re.findall(r'<page width="([\d.]+)" height="([\d.]+)">(.*?)</page>', bbox, re.S)
words = [[(float(a), float(b), float(c), float(d), w) for a, b, c, d, w in
          re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>', body)]
         for _, _, body in pages]
W, H = float(pages[0][0]), float(pages[0][1])
top, bottom, left, right = 0.78 * 72, H - 0.72 * 72, 0.95 * 72, W - 0.95 * 72


def is_full(i):  # cover or divider: no running header
    return not any(w[4] == "Photon" and w[1] < top for w in words[i])


# Content bottom from pixels, so figures count as content.
tmp = Path(tempfile.mkdtemp())
subprocess.run(["pdftoppm", "-r", "20", "-gray", pdf, str(tmp / "p")], check=True)
pgm = sorted(tmp.glob("p-*.pgm"))


def content_bottom(path):
    data = path.read_bytes()
    m = re.match(rb"P5\s+(\d+)\s+(\d+)\s+(\d+)\s", data)
    w, h = int(m.group(1)), int(m.group(2))
    px = data[m.end():]
    y0, y1 = int(h * top / H) + 1, int(h * bottom / H)
    last = y0
    for y in range(y0, y1):
        row = px[y * w + int(w * left / W): y * w + int(w * right / W)]
        if min(row) < 235:
            last = y
    return (last - y0) / (y1 - y0)


problems = []
n = len(pages)
for i in range(n):
    if is_full(i):
        continue
    p = i + 1
    nxt_full = i + 1 < n and is_full(i + 1)
    fill = content_bottom(pgm[i])
    if (fill < 0.70 and not nxt_full or fill < 0.30) and i != n - 1:
        problems.append(f"p{p}: blank, content ends at {fill:.0%} of the text area")
    body = [w for w in words[i] if top - 2 < w[1] < bottom]
    if body:
        last_y = max(w[1] for w in body)
        line = " ".join(w[4] for w in sorted(body, key=lambda w: w[0]) if abs(w[1] - last_y) < 3)
        line = re.sub(r"&amp;", "&", line).strip()
        if line in headings or re.sub(r"^\d+\s+", "", line) in headings:
            problems.append(f"p{p}: heading alone at the bottom: {line!r}")
        if line[-1:] in "-\u2010\u00ad" and not line.endswith("--"):
            problems.append(f"p{p}: word split across pages: {line[-30:]!r}")
    for x0, y0, x1, y1, w in words[i]:
        if (x1 > W - 0.5 * 72 or x0 < 0.5 * 72) and top < y0 < bottom:
            problems.append(f"p{p}: text off the page edge: {w!r}")
            break
print("\n".join(problems))
