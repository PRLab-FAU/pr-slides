#!/usr/bin/env python3
"""Recolor the compiled xfig figures (texfig_c/*.pdf + *.pstex_t) to the FAU color scheme.

    python3 scripts/recolor_figures.py [--dry-run] [names ...]

The old lecture palette (dark blue #003366, green #3d9e3d, tan, pure xfig colors) is mapped to
the FAU colors used by the TikZ figures on the slides: class 1 / lines FAUBlue, class 2 PhilOrange,
third curve NatGreen, reds RWRed. Grays, black and white stay. The jet colormap of svm-rbf2 is
mapped to a diverging FAUBlue - white - PhilOrange map.

Only colors are changed: the PDF content streams are rewritten in place (geometry untouched) and
the \\color[rgb]{...} commands of the pstex_t text overlays are replaced. The user-color
definitions of the xfig sources (texfig/*.fig) are updated too, so a later regeneration keeps the
new colors for those. Needs PyMuPDF (fitz).
"""
import argparse
import os
import re
import sys

import fitz

FAUBlue = (0 / 255, 47 / 255, 108 / 255)
PhilOrange = (232 / 255, 119 / 255, 34 / 255)
NatGreen = (67 / 255, 176 / 255, 42 / 255)
RWRed = (200 / 255, 16 / 255, 46 / 255)
RWDarkRed = (151 / 255, 27 / 255, 47 / 255)
PhilYellow = (255 / 255, 184 / 255, 28 / 255)


def tint(c, t):  # c!t (t in 0..1) mixed with white
    return tuple(t * a + (1 - t) for a in c)


# old color (as written by xfig / the old palette) -> new color
MAP = {
    (0.0, 0.2, 0.4): FAUBlue,            # bl3 dark blue
    (0.243, 0.624, 0.243): PhilOrange,    # gr3 green (second class / curve)
    (0.24, 0.62, 0.24): PhilOrange,
    (0.91, 0.95, 0.91): tint(PhilOrange, .10),   # gr1 light green fill
    (0.8, 0.91, 0.8): tint(PhilOrange, .20),     # gr2
    (0.0, 0.0, 1.0): FAUBlue,             # xfig pure blue
    (0.0, 1.0, 0.0): PhilOrange,          # xfig pure green (lime)
    (1.0, 0.0, 0.0): RWRed,               # xfig pure red
    (0.69, 0.0, 0.0): RWRed,              # xfig red3/red4
    (0.56, 0.0, 0.0): RWDarkRed,
    (0.51, 0.0, 0.0): RWDarkRed,
    (1.0, 0.72, 0.72): tint(RWRed, .30),  # light red fill
    (1.0, 1.0, 0.0): PhilYellow,          # xfig yellow
    (0.75, 0.38, 0.0): PhilOrange,        # brown2-ish orange
    (0.68, 0.6, 0.48): NatGreen,          # tan / khaki curves (third series)
    (0.675, 0.596, 0.471): NatGreen,
    (0.68, 0.6, 0.47): NatGreen,
    (0.74, 0.69, 0.57): NatGreen,
    (0.87, 0.82, 0.68): tint(FAUBlue, .12),      # beige fills
    (0.91, 0.87, 0.77): tint(FAUBlue, .07),
    (0.87, 0.83, 0.68): tint(FAUBlue, .12),
}
TOL = 0.012


def lookup(c):
    for k, v in MAP.items():
        if all(abs(a - b) <= TOL for a, b in zip(c, k)):
            return v
    return None


def jet(t):
    r = min(max(1.5 - abs(4 * t - 3), 0), 1)
    g = min(max(1.5 - abs(4 * t - 2), 0), 1)
    b = min(max(1.5 - abs(4 * t - 1), 0), 1)
    return (r, g, b)


JET = [(i / 511, jet(i / 511)) for i in range(512)]


def from_jet(c):
    """Map a (possibly pastel) jet/rainbow color by its hue to a diverging FAUBlue - white - PhilOrange
    color; the original saturation is kept as the blend towards white (pastel stays light)."""
    import colorsys
    h, s, v = colorsys.rgb_to_hsv(*c)
    if s < 0.08:
        return None
    hue = h * 360
    if hue > 300:          # magenta/violet end of the map = low end
        hue = 240
    t = 1 - min(hue, 240) / 240          # blue (240 deg) -> 0, red (0 deg) -> 1
    if t < .5:
        base = tuple(a + (1 - a) * (t / .5) for a in FAUBlue)
    else:
        base = tuple(1 + (a - 1) * ((t - .5) / .5) for a in PhilOrange)
    return tuple(1 - s * (1 - b) for b in base) if s < .9 else base


NUM = rb'(-?\d*\.?\d+)'
PAT = re.compile(rb'(?<![\w.])' + NUM + rb'\s+' + NUM + rb'\s+' + NUM + rb'\s+(rg|RG)\b')


def fmt(c):
    return b' '.join(('%.4f' % v).rstrip('0').rstrip('.').encode() or b'0' for v in c)


def recolor_pdf(path, use_jet, dry):
    doc = fitz.open(path)
    n = 0
    for x in range(1, doc.xref_length()):
        if not doc.xref_is_stream(x) or doc.xref_get_key(x, 'Subtype')[1] == '/Image':
            continue
        try:
            s = doc.xref_stream(x)
        except Exception:
            continue

        def sub(m):
            nonlocal n
            c = tuple(float(m.group(i)) for i in (1, 2, 3))
            new = lookup(c)
            if new is None and use_jet and max(c) - min(c) > 0.05:
                new = from_jet(c)
            if new is None:
                return m.group(0)
            n += 1
            return fmt(new) + b' ' + m.group(4)

        s2 = PAT.sub(sub, s)
        if s2 != s and not dry:
            doc.update_stream(x, s2)
    if n and not dry:
        tmp = path + '.tmp'
        doc.save(tmp, garbage=1, deflate=True)
        doc.close()
        os.replace(tmp, path)
    return n


TEXCOL = re.compile(r'\\color\[rgb\]\{([0-9.]+),([0-9.]+),([0-9.]+)\}')


def recolor_text(path, dry):
    s = open(path).read()
    n = 0

    def sub(m):
        nonlocal n
        new = lookup(tuple(float(m.group(i)) for i in (1, 2, 3)))
        if new is None:
            return m.group(0)
        n += 1
        return '\\color[rgb]{%.3f,%.3f,%.3f}' % new

    s2 = TEXCOL.sub(sub, s)
    if s2 != s and not dry:
        open(path, 'w').write(s2)
    return n


FIGCOL = re.compile(r'^0 (\d+) #([0-9a-fA-F]{6})$', re.M)


def recolor_fig(path, dry):
    s = open(path, errors='surrogateescape').read()
    n = 0

    def sub(m):
        nonlocal n
        h = m.group(2)
        new = lookup(tuple(round(int(h[i:i + 2], 16) / 255, 3) for i in (0, 2, 4)))
        if new is None:
            return m.group(0)
        n += 1
        return '0 %s #%02x%02x%02x' % (m.group(1), *(round(v * 255) for v in new))

    s2 = FIGCOL.sub(sub, s)
    if s2 != s and not dry:
        open(path, 'w', errors='surrogateescape').write(s2)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*', help='figure names (default: all in texfig_c)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    names = a.names or sorted({f.rsplit('.', 1)[0] for f in os.listdir('texfig_c') if f.endswith('.pdf')})
    total = 0
    for nm in names:
        p = f'texfig_c/{nm}.pdf'
        if not os.path.exists(p):
            print('missing', p, file=sys.stderr)
            continue
        n1 = recolor_pdf(p, use_jet=(nm == 'svm-rbf2'), dry=a.dry_run)
        n2 = recolor_text(f'texfig_c/{nm}.pstex_t', a.dry_run) if os.path.exists(f'texfig_c/{nm}.pstex_t') else 0
        n3 = recolor_fig(f'texfig/{nm}.fig', a.dry_run) if os.path.exists(f'texfig/{nm}.fig') else 0
        if n1 or n2 or n3:
            print(f'{nm}: pdf {n1}, pstex_t {n2}, fig {n3}')
        total += n1 + n2 + n3
    print('total replacements:', total)


if __name__ == '__main__':
    main()
