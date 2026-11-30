"""Draw any window of the layer picture, zoomed, with mm rulers and chosen overlays.

Usage:
  python ct_view.py WORK_DIR X0 Y0 X1 Y1 [--scale PX_PER_MM] [--show LIST] [--out FILE] [--labels]

LIST is a comma-separated choice of: alpha, evidence, band, texture, rings, texev, draft, judgement,
outline, plates, ignored (default: alpha,evidence,judgement,outline).

Coordinates are art mm (origin top-left of the picture, y down). Default scale fits about 900 px wide.
Overlays:
  alpha      picture edge (thin blue)
  evidence   automatic guess of the real outline: the picture edge moved inward by the band depth (orange)
  band       stretched-colour band found automatically, tinted magenta (background)
  texture    texture picture as background: green = fine texture, grey = flat, magenta = streaks
  rings      the picture edge moved inward by 0.25, 0.5, 0.75, 1.0, 1.5 and 2.0 mm (band depth candidates,
             yellow -> red -> purple, labelled); read the depth where the real edge sits, then use "edge": <depth>
  texev      second guess: where fine texture begins (green dashed-looking thin line)
  draft      vertices of draft.json (black dots, numbered with --labels)
  judgement  vertices of judgement.json (black dots, numbered with --labels; letters give the piece type)
  outline    the fitted outline from outline.json (green, square = corner node, yellow = smooth node)
  plates     plate A (blue), plate A with thin parts kept (light blue dashes), plate B (purple) from plates.json
  ignored    the "ignored" boxes (orange dashes) and "review" boxes (cyan) of judgement.json
Writes WORK_DIR/views/view_<x0>_<y0>_<x1>_<y1>_<show>[_<scale>].png unless --out is given, and prints the
path, so the same window drawn with other overlays or another scale does not overwrite the earlier picture.
"""
import sys
sys.dont_write_bytecode = True

sys.path.insert(0, __import__("os").path.dirname(__file__))
from ct_common import View, Work, read_json  # noqa: E402

import argparse

import numpy as np
from PIL import Image


SHOW = ("alpha", "evidence", "band", "texture", "rings", "texev", "draft", "judgement", "outline", "plates", "ignored")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("box", nargs=4, type=float, help="X0 Y0 X1 Y1: the window in art mm")
    ap.add_argument("--scale", type=float, help="px per mm (default: about 900 px wide)")
    ap.add_argument("--show", default="alpha,evidence,judgement,outline",
                    help="comma-separated overlays: " + ", ".join(SHOW))
    ap.add_argument("--out")
    ap.add_argument("--labels", action="store_true")
    ap.add_argument("--judgement", default="judgement.json")
    a = ap.parse_args()
    w = Work(a.work)
    x0, y0, x1, y1 = a.box
    s = a.scale or max(20.0, min(160.0, 900.0 / (x1 - x0)))
    show = set(x.strip() for x in a.show.split(",") if x.strip())
    bad = show - set(SHOW)
    if bad:
        raise SystemExit(f"unknown --show value(s): {sorted(bad)}; use some of: {', '.join(SHOW)}")
    rgba = w.art_rgba()
    if "band" in show and w.p("bleed.png").exists():
        rgba = np.asarray(Image.open(w.p("bleed.png")).convert("RGBA"))
    if "texture" in show and w.p("texture.png").exists():
        rgba = np.asarray(Image.open(w.p("texture.png")).convert("RGBA"))
    v = View(rgba, w.ppm, x0, y0, x1, y1, s)
    ev = read_json(w.p("evidence.json")) if w.p("evidence.json").exists() else None
    if ev and "alpha" in show:
        for c in ev["alpha"]:
            v.poly(c["pts"], (0, 170, 255, 255), w=1)
    if ev and "rings" in show:
        from shapely.geometry import box as _box
        from ct_fit import Evidence
        from ct_common import load_config
        region = Evidence(w, ev, load_config()).alpha_region().intersection(_box(x0 - 3, y0 - 3, x1 + 3, y1 + 3))
        ramp = [(0.25, (240, 200, 0)), (0.5, (245, 140, 0)), (0.75, (230, 60, 30)), (1.0, (200, 0, 90)), (1.5, (140, 0, 170)), (2.0, (60, 0, 200))]
        for d, col in ramp:
            g = region.buffer(-d, join_style=2, mitre_limit=5.0)
            for p in getattr(g, "geoms", [g]):
                if p.is_empty:
                    continue
                for ring in [p.exterior] + list(p.interiors):
                    pts = np.asarray(ring.coords)
                    v.poly(pts, col + (220,), w=1)
                    inb = pts[(pts[:, 0] > x0 + 0.3) & (pts[:, 0] < x1 - 0.6) & (pts[:, 1] > y0 + 0.4) & (pts[:, 1] < y1 - 0.2)]
                    if len(inb):
                        v.text(inb[len(inb) // 2], f"{d:g}", col=col + (255,), size=10)
    if ev and "evidence" in show:
        for c in ev["evidence"]:
            v.poly(c["pts"], (255, 120, 0, 230), w=2)
    if ev and "texev" in show:
        for c in ev.get("evidence_texture", []):
            v.poly(c["pts"], (0, 200, 90, 230), w=1)
    if "plates" in show and w.p("plates.json").exists():
        P = read_json(w.p("plates.json"))
        for key, col, wd in (("A_thin", (0, 160, 245, 200), 2), ("A", (0, 84, 224, 255), 2), ("B", (140, 40, 205, 255), 2)):
            for piece in P.get(key, []):
                for ring in [piece["outer"]] + piece["holes"]:
                    v.path(ring, col, w=wd)
    if "outline" in show and w.p("outline.json").exists():
        o = read_json(w.p("outline.json"))
        v.path(o["outer"], (0, 160, 70, 255), w=2, nodes=True)
        for h in o["holes"]:
            v.path(h["path"], (0, 160, 70, 255), w=2, nodes=True)
    for key, fname in (("draft", "draft.json"), ("judgement", a.judgement)):
        if key in show and w.p(fname).exists():
            J = read_json(w.p(fname))
            rings = [("", J["outer"])] + [(f"{h.get('name', 'h')}.", h["path"]) for h in J.get("holes", [])]
            for tag, ring in rings:
                v.dots([r[:2] for r in ring], (20, 20, 20, 255), r=3)
                if a.labels:
                    for k, r in enumerate(ring):
                        if x0 - 0.3 <= r[0] <= x1 + 0.3 and y0 - 0.3 <= r[1] <= y1 + 0.3:
                            t = r[2] if len(r) > 2 and isinstance(r[2], str) else "L"
                            v.text(r[:2], f"{tag}{k}{t}", size=11)
    if "ignored" in show and w.p(a.judgement).exists():
        from ct_common import ignored_boxes
        from PIL import ImageDraw
        J = read_json(w.p(a.judgement))
        d = ImageDraw.Draw(v.cv)
        for key, col in (("ignored", (255, 140, 0, 255)), ("review", (0, 170, 200, 255))):
            for bx in ignored_boxes(J, key):
                p0, p1 = v.T(bx[:2]), v.T(bx[2:])
                for xx in range(int(p0[0]), int(p1[0]), 12):
                    d.line([(xx, p0[1]), (min(xx + 6, p1[0]), p0[1])], fill=col, width=2)
                    d.line([(xx, p1[1]), (min(xx + 6, p1[0]), p1[1])], fill=col, width=2)
                for yy in range(int(p0[1]), int(p1[1]), 12):
                    d.line([(p0[0], yy), (p0[0], min(yy + 6, p1[1]))], fill=col, width=2)
                    d.line([(p1[0], yy), (p1[0], min(yy + 6, p1[1]))], fill=col, width=2)
    tag = "-".join(x for x in SHOW if x in show)
    out = a.out or str(w.p("views") / (f"view_{x0:g}_{y0:g}_{x1:g}_{y1:g}_{tag}" + (f"_{a.scale:g}" if a.scale else "") + ".png"))
    w.p("views").mkdir(exist_ok=True)
    v.save(out)
    print(out)


if __name__ == "__main__":
    main()
