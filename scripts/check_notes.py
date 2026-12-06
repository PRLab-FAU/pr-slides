#!/usr/bin/env python3
"""List the frames (and section starts) that have no speaker notes.

Speaker notes are comment lines starting with "%>" directly above a \\begin{frame} or \\section (blank
lines in between are allowed); scripts/build_pptx.py puts them into the notes of the PowerPoint slides.

Usage:  python3 scripts/check_notes.py                 # all chapter files
        python3 scripts/check_notes.py 09_perceptron   # selected chapters
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = re.compile(r"^\s*\\(begin\{frame\}|section\{)")


def missing(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    total, result, has_notes = 0, [], False
    for no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("%>"):
            has_notes = True
            continue
        if stripped == "":
            continue
        if TARGET.match(line):
            total += 1
            if not has_notes:
                result.append((no, stripped[:70]))
        has_notes = False
    return total, result


def main():
    names = sys.argv[1:] or sorted(p.stem for p in ROOT.glob("[0-2][0-9]_*.tex")) + ["nextTime"]
    bad = 0
    for name in names:
        path = ROOT / (Path(name).stem + ".tex")
        total, result = missing(path)
        bad += len(result)
        print(f"{path.name}: {total - len(result)}/{total} with notes")
        for no, text in result:
            print(f"  line {no}: {text}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
