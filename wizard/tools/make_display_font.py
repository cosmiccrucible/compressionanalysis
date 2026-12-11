"""Build "Crucible Display", the wizard's own display face (original design, no third-party outlines).

Usage: python make_display_font.py <out.ttf> [specimen.png]

A wide, squared "space console" face: monoline strokes on a 10 x 10 centreline grid, with 45-degree
chamfers on the top-left and bottom-right corners. Every glyph is a list of strokes (polylines,
offset to outlines with mitred joins and butt ends) and dots (squares). Overlapping contours all wind
the same way, so they union under the nonzero rule. Lower case maps to the capitals.
"""
import math
import sys

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

UPM = 1000
CAP = 700           # cap height (ink top)
S = 92              # stroke weight
UX = 62.0           # x grid unit (centreline width 10 -> 620)
UY = (CAP - S) / 10.0
SIDE = 52           # side bearing each side
C = 1.5             # chamfer, grid units

# Glyph data. ("w", width) sets the centreline width in grid units (default 10).
# Strokes are lists of (x, y) points; a stroke whose last point equals its first is closed.
# ("dot", x, y) is a square dot centred on the centreline point.
G = {
    "A": [[(0, 0), (0, 10 - C), (C, 10), (10, 10), (10, 0)], [(0, 5), (10, 5)]],
    "B": [[(0, 10), (10 - C, 10), (10 - C, 5)], [(0, 5), (10, 5), (10, C), (10 - C, 0), (0, 0), (0, 10)]],
    "C": [[(10, 10), (C, 10), (0, 10 - C), (0, 0), (10, 0)]],
    "D": [[(0, 0), (0, 10), (10 - C, 10), (10, 10 - C), (10, C), (10 - C, 0), (0, 0)]],
    "E": [[(10, 10), (C, 10), (0, 10 - C), (0, 0), (10, 0)], [(0, 5), (7, 5)]],
    "F": [[(10, 10), (C, 10), (0, 10 - C), (0, 0)], [(0, 5), (7, 5)]],
    "G": [[(10, 10), (C, 10), (0, 10 - C), (0, 0), (10 - C, 0), (10, C), (10, 4.5), (5.5, 4.5)]],
    "H": [[(0, 0), (0, 10)], [(10, 0), (10, 10)], [(0, 5), (10, 5)]],
    "I": [("w", 0), [(0, 0), (0, 10)]],
    "J": [[(10, 10), (10, C), (10 - C, 0), (0, 0), (0, 3)]],
    "K": [[(0, 0), (0, 10)], [(0, 5), (5, 5), (10, 10)], [(5, 5), (10, 0)]],
    "L": [[(0, 10), (0, 0), (10, 0)]],
    "M": [("w", 12), [(0, 0), (0, 10 - C), (C, 10), (12, 10), (12, 0)], [(6, 10), (6, 3)]],
    "N": [[(0, 0), (0, 10), (10 - C, 10), (10, 10 - C), (10, 0)]],
    "O": [[(C, 10), (10, 10), (10, C), (10 - C, 0), (0, 0), (0, 10 - C), (C, 10)]],
    "P": [[(0, 0), (0, 10 - C), (C, 10), (10, 10), (10, 5), (0, 5)]],
    "Q": [[(C, 10), (10, 10), (10, C), (10 - C, 0), (0, 0), (0, 10 - C), (C, 10)], [(6.5, 2.5), (10.5, -1.0)]],
    "R": [[(0, 0), (0, 10 - C), (C, 10), (10, 10), (10, 5), (0, 5)], [(5.5, 5), (10, 0)]],
    "S": [[(10, 10), (C, 10), (0, 10 - C), (0, 5), (10, 5), (10, C), (10 - C, 0), (0, 0)]],
    "T": [[(0, 10), (10, 10)], [(5, 10), (5, 0)]],
    "U": [[(0, 10), (0, 0), (10 - C, 0), (10, C), (10, 10)]],
    "V": [[(0, 10), (0, 4), (5, 0), (10, 4), (10, 10)]],
    "W": [("w", 12), [(0, 10), (0, 0), (12 - C, 0), (12, C), (12, 10)], [(6, 0), (6, 7)]],
    "X": [[(0, 10), (10, 0)], [(0, 0), (10, 10)]],
    "Y": [[(0, 10), (0, 5), (10, 5)], [(10, 10), (10, C), (10 - C, 0), (0, 0)]],
    "Z": [[(0, 10), (10, 10), (10, 6.5), (0, 3.5), (0, 0), (10, 0)]],
    "0": [("w", 9), [(C, 10), (9, 10), (9, C), (9 - C, 0), (0, 0), (0, 10 - C), (C, 10)], [(3, 3), (6, 7)]],
    "1": [("w", 3), [(0, 10 - C), (C, 10), (3, 10), (3, 0)]],
    "2": [("w", 9), [(0, 10), (9 - C, 10), (9, 10 - C), (9, 5), (0, 5), (0, 0), (9, 0)]],
    "3": [("w", 9), [(0, 10), (9, 10), (9, C), (9 - C, 0), (0, 0)], [(2.5, 5), (9, 5)]],
    "4": [("w", 9), [(0, 10), (0, 4), (9, 4)], [(7, 7.5), (7, 0)]],
    "5": [("w", 9), [(9, 10), (0, 10), (0, 5), (9, 5), (9, C), (9 - C, 0), (0, 0)]],
    "6": [("w", 9), [(9, 10), (C, 10), (0, 10 - C), (0, 0), (9, 0), (9, 5), (0, 5)]],
    "7": [("w", 9), [(0, 10), (9 - C, 10), (9, 10 - C), (9, 0)]],
    "8": [("w", 9), [(C, 10), (9, 10), (9, C), (9 - C, 0), (0, 0), (0, 10 - C), (C, 10)], [(0, 5), (9, 5)]],
    "9": [("w", 9), [(9, 5), (0, 5), (0, 10), (9, 10), (9, C), (9 - C, 0), (0, 0)]],
    ".": [("w", 0), ("dot", 0, 0)],
    ",": [("w", 0), ("dot", 0, 0), [(0, 0), (-0.8, -2.0)]],
    ":": [("w", 0), ("dot", 0, 0), ("dot", 0, 6)],
    ";": [("w", 0), ("dot", 0, 6), ("dot", 0, 0), [(0, 0), (-0.8, -2.0)]],
    "-": [("w", 5), [(0, 5), (5, 5)]],
    "_": [("w", 10), [(0, -1.5), (10, -1.5)]],
    "+": [("w", 6), [(0, 5), (6, 5)], [(3, 2), (3, 8)]],
    "=": [("w", 6), [(0, 6.5), (6, 6.5)], [(0, 3.5), (6, 3.5)]],
    "/": [("w", 6), [(0, 0), (6, 10)]],
    "\\": [("w", 6), [(0, 10), (6, 0)]],
    "|": [("w", 0), [(0, -1.5), (0, 11.5)]],
    ">": [("w", 5), [(0, 9), (5, 5), (0, 1)]],
    "<": [("w", 5), [(5, 9), (0, 5), (5, 1)]],
    "(": [("w", 2.5), [(2.5, 11), (0, 8.5), (0, 1.5), (2.5, -1)]],
    ")": [("w", 2.5), [(0, 11), (2.5, 8.5), (2.5, 1.5), (0, -1)]],
    "[": [("w", 2.5), [(2.5, 11), (0, 11), (0, -1), (2.5, -1)]],
    "]": [("w", 2.5), [(0, 11), (2.5, 11), (2.5, -1), (0, -1)]],
    "'": [("w", 0), [(0, 10), (0, 7)]],
    '"': [("w", 2.5), [(0, 10), (0, 7)], [(2.5, 10), (2.5, 7)]],
    "!": [("w", 0), [(0, 10), (0, 3.2)], ("dot", 0, 0)],
    "?": [("w", 9), [(0, 10 - C), (C, 10), (9, 10), (9, 5.5), (4.5, 5.5), (4.5, 3.2)], ("dot", 4.5, 0)],
    "%": [("w", 9), [(0, 0), (9, 10)], ("dot", 0.6, 9.2), ("dot", 8.4, 0.8)],
    "#": [("w", 9), [(2.5, 0), (3.5, 10)], [(5.5, 0), (6.5, 10)], [(0, 3.5), (9, 3.5)], [(0, 6.5), (9, 6.5)]],
    "&": [[(10, 0), (C, 0), (0, C), (0, 5), (7, 5)], [(7, 0), (7, 10 - C), (7 - C, 10), (1, 10), (1, 5)]],
    "*": [("w", 6), [(3, 3.5), (3, 9.5)], [(0.4, 5), (5.6, 8)], [(0.4, 8), (5.6, 5)]],
    "@": [[(7, 3), (3.5, 3), (3.5, 7), (7, 7), (7, 0), (C, 0), (0, C), (0, 10), (10 - C, 10), (10, 10 - C), (10, 3)]],
    "~": [("w", 8), [(0, 4.5), (2, 6), (6, 4.5), (8, 6)]],
}


def offset_polyline(pts, half, closed):
    """Outline of a polyline stroked at width 2*half: mitred joins (bevelled when very sharp), butt ends.
    Returns a list of contours (one for an open stroke, outer + inner for a closed one)."""
    if closed and pts[0] == pts[-1]:
        pts = pts[:-1]
    n = len(pts)

    def norm(a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        return (-dy / L, dx / L)

    def side(sign):
        out = []
        segs = n if closed else n - 1
        normals = [norm(pts[i], pts[(i + 1) % n]) for i in range(segs)]
        for i in range(n):
            if not closed and i == 0:
                nx, ny = normals[0]
                out.append((pts[0][0] + sign * half * nx, pts[0][1] + sign * half * ny))
                continue
            if not closed and i == n - 1:
                nx, ny = normals[-1]
                out.append((pts[i][0] + sign * half * nx, pts[i][1] + sign * half * ny))
                continue
            n0 = normals[(i - 1) % segs]
            n1 = normals[i % segs]
            mx, my = n0[0] + n1[0], n0[1] + n1[1]
            ml = math.hypot(mx, my)
            cosh = ml / 2.0
            if cosh < 0.35:   # very sharp: bevel
                out.append((pts[i][0] + sign * half * n0[0], pts[i][1] + sign * half * n0[1]))
                out.append((pts[i][0] + sign * half * n1[0], pts[i][1] + sign * half * n1[1]))
            else:
                k = half / cosh
                out.append((pts[i][0] + sign * k * mx / ml, pts[i][1] + sign * k * my / ml))
        return out

    left, right = side(+1), side(-1)
    if closed:
        return [left, right]
    return [left + right[::-1]]


def area(c):
    return sum(c[i][0] * c[(i + 1) % len(c)][1] - c[(i + 1) % len(c)][0] * c[i][1] for i in range(len(c))) / 2.0


def build_glyph(spec):
    w = 10.0
    for item in spec:
        if isinstance(item, tuple) and item[0] == "w":
            w = float(item[1])
    contours = []
    half = S / 2.0

    def P(x, y):
        return (SIDE + half + x * UX, half + y * UY)

    for item in spec:
        if isinstance(item, tuple) and item[0] == "w":
            continue
        if isinstance(item, tuple) and item[0] == "dot":
            cx, cy = P(item[1], item[2])
            d = half * 1.1
            contours.append([(cx - d, cy - d), (cx - d, cy + d), (cx + d, cy + d), (cx + d, cy - d)])
            continue
        pts = [P(x, y) for x, y in item]
        closed = item[0] == item[-1]
        cs = offset_polyline(pts, half, closed)
        if closed:
            outer, inner = sorted(cs, key=lambda c: abs(area(c)), reverse=True)
            if area(outer) > 0:
                outer = outer[::-1]          # TrueType: outer contours clockwise
            if area(inner) < 0:
                inner = inner[::-1]          # holes counter-clockwise
            contours += [outer, inner]
        else:
            c = cs[0]
            if area(c) > 0:
                c = c[::-1]
            contours.append(c)
    advance = int(round(SIDE * 2 + S + w * UX))
    pen = TTGlyphPen(None)
    for c in contours:
        pen.moveTo(tuple(int(round(v)) for v in c[0]))
        for p in c[1:]:
            pen.lineTo(tuple(int(round(v)) for v in p))
        pen.closePath()
    g = pen.glyph()
    if g.numberOfContours > 0:
        g.flags[0] |= 0x40                   # OVERLAP_SIMPLE: contours overlap on purpose
    return g, advance


def main():
    out = sys.argv[1]
    names = {".notdef": ".notdef", " ": "space"}
    glyphs, metrics, cmap = {}, {}, {}
    nd = TTGlyphPen(None)
    for c in ([(60, 0), (60, CAP), (540, CAP), (540, 0)], [(120, 60), (480, 60), (480, CAP - 60), (120, CAP - 60)]):
        nd.moveTo(c[0])
        for p in c[1:]:
            nd.lineTo(p)
        nd.closePath()
    glyphs[".notdef"], metrics[".notdef"] = nd.glyph(), (600, 60)
    glyphs["space"], metrics["space"] = TTGlyphPen(None).glyph(), (int(SIDE * 2 + S + 5 * UX), 0)
    cmap[ord(" ")] = "space"
    for ch_, spec in G.items():
        name = "uni%04X" % ord(ch_)
        g, adv = build_glyph(spec)
        glyphs[name] = g
        metrics[name] = (adv, SIDE)
        cmap[ord(ch_)] = name
        if ch_.isalpha():
            cmap[ord(ch_.lower())] = name    # lower case shows the capitals
    order = [".notdef", "space"] + [n for n in glyphs if n not in (".notdef", "space")]
    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    for n in order:
        g = glyphs[n]
        g.recalcBounds(fb.font["glyf"])
        lsb = getattr(g, "xMin", 0) if g.numberOfContours else 0
        metrics[n] = (metrics[n][0], lsb)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=900, descent=-200)
    fb.setupNameTable({"familyName": "Crucible Display", "styleName": "Regular",
                       "copyright": "Original design for CompLens / Cosmic Crucible Engineering, generated by make_display_font.py",
                       "uniqueFontIdentifier": "CrucibleDisplay-Regular", "fullName": "Crucible Display Regular",
                       "psName": "CrucibleDisplay-Regular", "version": "Version 1.000"})
    fb.setupOS2(sTypoAscender=900, sTypoDescender=-200, sTypoLineGap=0, usWinAscent=950, usWinDescent=250,
                sCapHeight=CAP, sxHeight=CAP, fsType=0)
    fb.setupPost()
    fb.save(out)

    if len(sys.argv) > 2:
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (1400, 420), (20, 18, 17))
        d = ImageDraw.Draw(img)
        y = 20
        for size, text in ((56, "COMPRESSION LENS"), (40, "COSMIC CRUCIBLE ENGINEERING"),
                           (30, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"), (30, "0123456789 .,:;-_+=/\\|<>()[]'\"!?%#&*@~"),
                           (26, "PROJECT  SOURCE  AUDIO  UNIT  ROLES  LOOP TEST  SESSION  RESULTS"),
                           (22, "I'VE SET THE KNOBS -> NEXT    4. UNIT    APPLY AND TEST ENGINE")):
            d.text((20, y), text, font=ImageFont.truetype(out, size), fill=(255, 179, 71))
            y += int(size * 1.45)
        img.save(sys.argv[2])


if __name__ == "__main__":
    main()
