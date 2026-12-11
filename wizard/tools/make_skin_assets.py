"""Make the wizard skin assets from the mockup's front.png (the uigraphics folder).

Usage: python make_skin_assets.py <front.png> <out dir>
Writes frame_rgb.jpg (colour) and frame_alpha.png (mask); the wizard joins them at startup.

The engraved title and footer are removed (the wizard draws them live in its display font)
by rebuilding each bar's middle from its own clean wood, cross-faded at the joins.
"""
import sys
from PIL import Image

import os
src, outdir = sys.argv[1], sys.argv[2]
f = Image.open(src).convert("RGBA")
W, H = f.size

def rebuild_bar(img, y0, y1, clean_spans, x0=40, x1=W - 40, fade=40):
    """Replace columns x0..x1 of rows y0..y1 with clean segments laid end to end, stretched to fit."""
    segs = [img.crop((a, y0, b, y1)) for a, b in clean_spans]
    total = sum(s.width for s in segs) - fade * (len(segs) - 1)
    out = Image.new("RGBA", (total, y1 - y0))
    x = 0
    for i, s in enumerate(segs):
        if i == 0:
            out.paste(s, (0, 0))
        else:
            # cross-fade the overlap
            for dx in range(fade):
                t = (dx + 0.5) / fade
                for yy in range(s.height):
                    a = out.getpixel((x + dx, yy))
                    b = s.getpixel((dx, yy))
                    out.putpixel((x + dx, yy), tuple(int(a[k] * (1 - t) + b[k] * t) for k in range(4)))
            out.paste(s.crop((fade, 0, s.width, s.height)), (x + fade, 0))
        x += s.width - fade
    out = out.resize((x1 - x0, y1 - y0), Image.LANCZOS)
    img.paste(out, (x0, y0))

g = f.copy()
rebuild_bar(g, 0, 42, [(40, 395), (860, W - 40)])
rebuild_bar(g, 880, H, [(40, 266), (990, W - 40)])
a = g.split()[3]
rgb = Image.composite(g.convert("RGB"), Image.new("RGB", g.size), a.point(lambda v: 255 if v > 0 else 0))
rgb.save(os.path.join(outdir, "frame_rgb.jpg"), quality=90, optimize=True)
a.save(os.path.join(outdir, "frame_alpha.png"), optimize=True)
