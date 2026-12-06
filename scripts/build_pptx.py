#!/usr/bin/env python3
"""Convert the chapter PDFs (chapters/*.pdf) to PowerPoint for presenting.

Every PDF page (including each Beamer overlay step) becomes one full-bleed 16:9 slide, rasterized at
200 dpi. On top of the picture the script restores what a picture loses:

* web links (videos, transcripts, books, Geek Break QR codes) become transparent click areas, and
* media embedded with beamer's \\movie{<image>}{audio/<file>} (the ICA cocktail-party demo, the AIBO
  recording) becomes a playable media object over the image: the clip is wrapped with ffmpeg into a
  small MP4 whose still frame is the image from the slide (without ffmpeg it stays a picture).

Speaker notes: comment lines starting with "%>" directly above a \\begin{frame} (blank lines in between
are allowed) are the notes of that frame; a line "%>" alone starts a new paragraph. The LaTeX build writes
build/pr-<chapter>.pagemap (page, file, line of the frame, see pr.tex), which tells which frame every page
belongs to; all overlay pages of a frame get the frame's notes.

Usage:  python3 scripts/build_pptx.py                      # every PDF in chapters/
        python3 scripts/build_pptx.py 12_svm 15_kernels    # selected chapters (or chapters/12_svm.pdf)
        make pptx                                          # build the chapter PDFs, then convert all
Build the chapter PDFs first (make chapters); the result is chapters/<NN_name>.pptx.
Same approach as tools/build_pptx.py in the software-engineering lecture. Needs PyMuPDF, python-pptx and
(for the media clips) ffmpeg.
"""
import argparse
import io
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import fitz  # PyMuPDF
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS = ROOT / "chapters"
DPI = 200
FFMPEG = shutil.which("ffmpeg")
fitz.TOOLS.mupdf_display_errors(False)  # Screen (media) annotations have no appearance stream -- expected


def media_clip(page, annot, tmp: Path, cache: dict):
    """MP4 (poster still + audio) and poster PNG for a beamer \\movie annotation, or None."""
    name = annot.info.get("title") or ""
    src = ROOT / "audio" / name
    if not src.exists() or not FFMPEG:
        if not src.exists():
            print(f"  warning: media file {src.relative_to(ROOT)} not found (page {page.number + 1})", file=sys.stderr)
        return None
    key = (name, tuple(round(v) for v in annot.rect))
    if key not in cache:
        i = len(cache)
        poster = tmp / f"poster{i}.png"
        page.get_pixmap(dpi=DPI, clip=annot.rect).save(poster)
        mp4 = tmp / f"clip{i}.mp4"
        subprocess.run([FFMPEG, "-v", "error", "-y", "-loop", "1", "-i", str(poster), "-i", str(src),
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-tune", "stillimage",
                        "-pix_fmt", "yuv420p", "-r", "5", "-c:a", "aac", "-b:a", "128k", "-shortest", str(mp4)],
                       check=True)
        cache[key] = (mp4, poster)
    return cache[key]


def notes_above(path: Path, cache: dict) -> dict:
    """{line number: notes text} for every line of a .tex file that has "%>" notes above it."""
    if path not in cache:
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        notes, block = {}, []
        for no, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith("%>"):
                block.append(stripped[2:].strip())
            elif stripped == "":
                continue  # blank lines between the notes and the frame are allowed
            else:
                if block:
                    paragraphs = " ".join(t if t else "\n\n" for t in block)
                    notes[no] = "\n\n".join(p.strip() for p in paragraphs.split("\n\n") if p.strip())
                block = []
        cache[path] = notes
    return cache[path]


def mode_blocks(path: Path) -> list:
    """[(end line, [frame lines])] of the \\mode<...>{...} blocks that are typeset in presentation mode."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks, i = [], 0
    while i < len(lines):
        m = re.match(r"\s*\\mode<([^>]*)>\s*\{", lines[i])
        if m and re.search(r"beamer|presentation|all", m.group(1)):
            depth, frames, j = 0, [], i
            while j < len(lines):
                code = re.sub(r"(?<!\\)%.*", "", lines[j])
                if j > i and re.match(r"\s*\\begin\{frame\}", code):
                    frames.append(j + 1)
                depth += code.count("{") - code.count("\\{") - (code.count("}") - code.count("\\}"))
                if depth <= 0 and j >= i:
                    break
                j += 1
            blocks.append((j + 1, frames))
            i = j
        i += 1
    return blocks


def page_notes(pdf_path: Path) -> dict:
    """{page index: notes text} from build/pr-<chapter>.pagemap and the "%>" comments in the sources."""
    pagemap = ROOT / "build" / f"pr-{pdf_path.stem}.pagemap"
    if not pagemap.exists():
        print(f"  warning: {pagemap.relative_to(ROOT)} not found -- no speaker notes", file=sys.stderr)
        return {}
    cache, result, entries = {}, {}, []
    for entry in pagemap.read_text(encoding="utf-8").splitlines():
        parts = entry.split()
        if len(parts) >= 3 and parts[0].isdigit() and parts[2].isdigit():
            entries.append((int(parts[0]), parts[1], int(parts[2]), int(parts[3]) if len(parts) > 3 else 0))
    # frames read inside a \mode<...>{...} block all report the block's last line: give the k-th frame of the
    # block (in running frame number order) the notes of the k-th frame in the source
    remap = {}
    for name, line in {(e[1], e[2]) for e in entries}:
        if notes_above(ROOT / name, cache).get(line):
            continue
        for end, frames in mode_blocks(ROOT / name):
            if end == line and frames:
                seqs = sorted({e[3] for e in entries if (e[1], e[2]) == (name, line)})
                for k, seq in enumerate(seqs[:len(frames)]):
                    remap[(name, line, seq)] = frames[k]
    for page, name, line, seq in entries:
        text = notes_above(ROOT / name, cache).get(remap.get((name, line, seq), line))
        if text:
            result[page - 1] = text
    return result


def build(pdf_path: Path) -> Path:
    doc = fitz.open(pdf_path)
    notes = page_notes(pdf_path)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    links = media = 0
    tmp = Path(tempfile.mkdtemp(prefix="pptx-media-"))
    cache = {}
    for page in doc:
        pw, ph = page.rect.width, page.rect.height
        slide = prs.slides.add_slide(blank)
        png = page.get_pixmap(dpi=DPI).tobytes("png")
        slide.shapes.add_picture(io.BytesIO(png), 0, 0, prs.slide_width, prs.slide_height)
        if page.number in notes:
            slide.notes_slide.notes_text_frame.text = notes[page.number]

        def box(r):
            return (int(prs.slide_width * r.x0 / pw), int(prs.slide_height * r.y0 / ph),
                    int(prs.slide_width * r.width / pw), int(prs.slide_height * r.height / ph))

        for annot in page.annots(types=[fitz.PDF_ANNOT_SCREEN]) or []:
            clip = media_clip(page, annot, tmp, cache)
            if clip:
                slide.shapes.add_movie(str(clip[0]), *box(annot.rect), poster_frame_image=str(clip[1]),
                                       mime_type="video/mp4")
                media += 1

        for link in page.get_links():
            uri = link.get("uri")
            if not uri:
                continue  # internal links (navigation, \hyperlink) have no slide equivalent
            shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, *box(link["from"]))
            shape.fill.background()
            shape.line.fill.background()
            shape.shadow.inherit = False
            shape.click_action.hyperlink.address = uri
            links += 1
    out = pdf_path.with_suffix(".pptx")
    prs.save(out)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{out.relative_to(ROOT)}: {len(doc)} slides, {len(notes)} with notes, {links} links"
          + (f", {media} media clips" if media else ""))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chapters", nargs="*", help="chapter names, e.g. 12_svm (default: all chapters/*.pdf)")
    args = ap.parse_args()
    if args.chapters:
        pdfs = [CHAPTERS / (Path(c).stem + ".pdf") for c in args.chapters]
    else:
        pdfs = sorted(CHAPTERS.glob("*.pdf"))
    if not pdfs:
        ap.error("no chapter PDFs found -- run make chapters first")
    for pdf in pdfs:
        if not pdf.exists():
            print(f"{pdf.stem}: {pdf.relative_to(ROOT)} not found -- run scripts/build_chapters.sh {pdf.stem}",
                  file=sys.stderr)
            continue
        build(pdf)


if __name__ == "__main__":
    main()
