"""Put the rendered panels of render_breaks.py side by side with plain captions.

    python scripts/caption_breaks.py 00028_h00_s5 00012_h43_s5 --frame 9 --out breaks_walls.png
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_v2 import ROOT

FOLDER = ROOT / "outputs/visuals"
PANELS = [("teacher", "Teacher (fracture-modes, slow)"), ("rule", "Radius rule (common game trick)"), ("rift", "RIFT (this project)")]


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def sheet(names, frame):
    rows = []
    for name in names:
        d = np.load(FOLDER / f"{name}.npz")
        images = [Image.open(FOLDER / f"{name}_{p}_{frame:03d}.png").convert("RGB") for p, _ in PANELS]
        w, h = images[0].size
        top = 56
        row = Image.new("RGB", (3 * w + 20, h + top), "white")
        for k, ((panel, title), im) in enumerate(zip(PANELS, images)):
            row.paste(im, (k * (w + 10), top))
            count = int(d[panel].max())
            ImageDraw.Draw(row).text((k * (w + 10) + 12, 14), f"{title}: {count} loose pieces", fill=(30, 30, 30), font=font(w // 34))
        rows.append(row)
    out = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--frame", type=int, default=9)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    sheet(args.names, args.frame).save(FOLDER / args.out)


if __name__ == "__main__":
    main()
