"""Fill the contents page numbers: read section pages from a first-pass PDF, write _built.html."""
import re
import subprocess
import sys

pdf, src, out = sys.argv[1:4]
html = open(src).read()
# Numbered sections: <h2 id="pN"><span class="num">N</span>Title</h2>. Unnumbered: <h1 id="pN" ...>Title</h1>.
numbered = {int(m.group(1)): m.group(2) for m in
            re.finditer(r'<h2 [^>]*id="p(\d+)"[^>]*><span class="num">\d+</span>(.*?)</h2>', html)}
plain = {int(m.group(1)): m.group(2) for m in re.finditer(r'<h1 id="p(\d+)"[^>]*>(.*?)</h1>', html)}
n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
pages = {}
for i in range(3, n + 1):
    text = subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", pdf, "-"],
                          capture_output=True, text=True).stdout
    for k, title in numbered.items():
        if k not in pages and (re.search(rf"^\s*{k}\s+{re.escape(title)}\s*$", text, re.M) or
                               re.search(rf"^\s*Section {k}\s*\n\s*{re.escape(title)}\s*$", text, re.M)):
            pages[k] = i
    for k, title in plain.items():
        if k not in pages and re.search(rf"^\s*{re.escape(title)}\s*$", text, re.M):
            pages[k] = i
wanted = {int(k) for k in re.findall(r"@p(\d+)<", html)}
missing = sorted(wanted - set(pages))
if missing:
    sys.exit(f"contents: no page found for sections {missing}")


def entry(m):
    k = int(m.group(2))
    return f'<a class="e" href="#p{k}"><span>{m.group(1)}</span><span>{pages[k]}</span></a>'


html = re.sub(r'<div class="e"><span>(.*?)</span><span>@p(\d+)</span></div>', entry, html)
open(out, "w").write(html)
