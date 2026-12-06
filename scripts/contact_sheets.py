#!/usr/bin/env python3
"""Render a PDF into labelled contact sheets for visual layout review.

    python3 scripts/contact_sheets.py chapters/02_bayes_classifier.pdf out_dir [--cols 3 --rows 3 --dpi 60]

Each sheet holds cols x rows pages; every page is framed and labelled with its
page number so layout problems (text running into the footer, cut-off figures,
overlapping boxes) can be located quickly.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("pdf")
ap.add_argument("out")
ap.add_argument("--cols", type=int, default=3)
ap.add_argument("--rows", type=int, default=3)
ap.add_argument("--dpi", type=int, default=60)
a = ap.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
stem = Path(a.pdf).stem
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(["pdftoppm", "-r", str(a.dpi), "-png", a.pdf, f"{tmp}/p"], check=True)
    pages = sorted(Path(tmp).glob("p-*.png"), key=lambda p: int(p.stem.split("-")[1]))
    per = a.cols * a.rows
    for s in range(0, len(pages), per):
        imgs = [Image.open(p).convert("RGB") for p in pages[s:s + per]]
        w, h = imgs[0].size
        pad, lab = 8, 18
        sheet = Image.new("RGB", (a.cols * (w + pad) + pad, a.rows * (h + pad + lab) + pad), (90, 90, 90))
        d = ImageDraw.Draw(sheet)
        for i, im in enumerate(imgs):
            x = pad + (i % a.cols) * (w + pad)
            y = pad + (i // a.cols) * (h + pad + lab)
            d.text((x + 2, y + 2), f"p{s + i + 1}", fill=(255, 255, 0))
            sheet.paste(im, (x, y + lab))
        sheet.save(out / f"{stem}_{s // per + 1:02d}.png")
        print(out / f"{stem}_{s // per + 1:02d}.png")
