"""Builds the README banner and the GitHub social preview from the Frontier photo.

Usage: python docs/img/make_banner.py PATH_TO_PHOTO
The photo is credited in docs/img/CREDITS.md. Needs Pillow and the Avenir Next font (macOS).
"""

import sys

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Avenir Next.ttc"
BOLD, DEMI, ITALIC, HEAVY = 0, 2, 4, 8

KICKER = "PHOTON-INSPIRED ROBUSTNESS LAB"
TITLE = "An open framework for AI vulnerability discovery"
SUB = "Turns a DeepHyper search around to hunt for the conditions that make language models fail, on hardware you own"
FOOT = "INDEPENDENT PROJECT  ·  NOT AFFILIATED WITH ORNL"


def font(face, size):
    return ImageFont.truetype(FONT, size, index=face)


def wrap(draw, text, f, width):
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if draw.textlength(t, font=f) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def build(photo, W, H, out, cabinet_x, title_px, textw_frac):
    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    pw = round(photo.width * H / photo.height)
    ph = photo.resize((pw, H), Image.LANCZOS)
    # Put the open cabinet (about 49% across the photo) at cabinet_x of the canvas width.
    x0 = int(W * cabinet_x - pw * 0.49)
    canvas.paste(ph, (x0, 0))

    # Fade the photo into black on its left side, the way a hero banner does.
    fade = Image.new("L", (W, H), 0)
    fd = ImageDraw.Draw(fade)
    span = int(pw * 0.40)
    for x in range(W):
        if x < x0:
            a = 255
        elif x < x0 + span:
            a = int(255 * (1 - (x - x0) / span) ** 1.6)
        else:
            a = 0
        fd.line([(x, 0), (x, H)], fill=a)
    canvas = Image.composite(Image.new("RGB", (W, H), (0, 0, 0)), canvas, fade)

    d = ImageDraw.Draw(canvas)
    s = H / 1000
    left = int(110 * s)
    textw = int(W * textw_frac)

    fk, ft, fs, ff = font(DEMI, int(34 * s)), font(HEAVY, int(title_px * s)), font(ITALIC, int(46 * s)), font(DEMI, int(26 * s))
    y = int(230 * s)
    d.text((left, y), KICKER, font=fk, fill=(235, 235, 235))
    y += int(70 * s)
    for line in wrap(d, TITLE, ft, textw):
        d.text((left, y), line, font=ft, fill=(255, 255, 255))
        y += int(title_px * 1.12 * s)
    y += int(40 * s)
    for line in wrap(d, SUB, fs, textw):
        d.text((left, y), line, font=fs, fill=(240, 240, 240))
        y += int(66 * s)
    d.text((left, H - int(110 * s)), FOOT, font=ff, fill=(200, 200, 200))
    canvas.save(out, quality=86, optimize=True, progressive=True)


if __name__ == "__main__":
    src = Image.open(sys.argv[1]).convert("RGB")
    build(src, 2400, 1000, "docs/img/frontier-banner.jpg", cabinet_x=0.72, title_px=104, textw_frac=0.56)
    build(src, 1280, 640, "docs/img/social-preview.jpg", cabinet_x=0.80, title_px=92, textw_frac=0.56)
