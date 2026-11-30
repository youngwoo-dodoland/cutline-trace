"""Step 0. Take one layer picture into a work folder.

Usage:
  python ct_extract.py INPUT [--layer NAME] [--width-mm W] [--height-mm H] [--frame-inset-mm L [R [B [T]]]] [--out DIR] [--list]

INPUT is a transparent PNG, or an AI (PDF-compatible) / PDF file with --layer.
Only the pictures placed on the layer are read. Vector paths in the file are never read or drawn,
so answer lines kept in other layers stay unseen.

Writes <out>/work/<layer>/art.png and meta.json. <out> defaults to <input folder>/<input name>_cutline/.
meta.json holds the scale (ppm, px per mm), the picture size in mm, where it sat on the page, whether
the picture carries a frame bleed, which sides look like frame sides, and the frame lines (art mm).
"""
import sys
sys.dont_write_bytecode = True

sys.path.insert(0, __import__("os").path.dirname(__file__))
from ct_common import Work, load_config, write_json  # noqa: E402

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

MM = 25.4 / 72.0


def list_layers(src):
    import pymupdf
    doc = pymupdf.open(src, filetype="pdf")
    page = doc[0]
    log = [e for e in page.get_bboxlog(layers=True) if "image" in e[0]]
    info = page.get_image_info(xrefs=True)
    names = [v.get("name") for v in doc.get_ocgs().values()]
    per = {}
    for e, i in zip(log, info):
        per.setdefault(e[2], []).append((i["xref"], i["width"], i["height"], [round(v * MM, 2) for v in i["bbox"]]))
    return names, per


def from_pdf(src, layer, pick=None, want_w=67.0):
    import pymupdf
    doc = pymupdf.open(src, filetype="pdf")
    page = doc[0]
    log = [e for e in page.get_bboxlog(layers=True) if "image" in e[0]]
    info = page.get_image_info(xrefs=True)
    cands = [i for e, i in zip(log, info) if e[2] == layer]
    if not cands:
        raise SystemExit(f"no picture on layer {layer!r}; layers with pictures: {sorted(set(e[2] for e in log))}")
    if pick:
        best = next((i for i in cands if i["xref"] == pick), None)
        if best is None:
            raise SystemExit(f"xref {pick} is not on layer {layer!r}")
    else:
        # the picture about art_width_with_bleed wide wins (the layer art with its 1 mm frame bleed), then the largest
        best = max(cands, key=lambda i: (abs((i["bbox"][2] - i["bbox"][0]) * MM - want_w) < 0.8, i["width"] * i["height"]))
    xref = best["xref"]
    base = pymupdf.Pixmap(doc, xref)
    if base.colorspace and base.colorspace.n == 4:
        base = pymupdf.Pixmap(pymupdf.csRGB, base)
    smask = doc.extract_image(xref).get("smask")
    if smask:
        mask = pymupdf.Pixmap(doc, smask)
        if base.alpha:
            base = pymupdf.Pixmap(base, 0)
        base = pymupdf.Pixmap(base, mask)
    # samples of a pixmap with alpha are premultiplied; going through PNG gives straight colours
    import io
    arr = np.asarray(Image.open(io.BytesIO(base.tobytes("png"))).convert("RGBA")).copy()
    a, b, c, d, e, f = best["transform"]
    if abs(b) > 1e-6 or abs(c) > 1e-6:
        raise SystemExit("the picture is rotated on the page; rotate it upright first")
    if page.rotation:
        raise SystemExit("the page is rotated; save it unrotated first")
    if a < 0:
        arr = arr[:, ::-1]
    if d < 0:
        arr = arr[::-1]
    bb = [v * MM for v in best["bbox"]]
    others = [[i["xref"], i["width"], i["height"], [round(v * MM, 2) for v in i["bbox"]]] for i in cands if i is not best]
    if others:
        print(f"note: layer {layer!r} holds {len(others) + 1} pictures; taken xref {xref} {[round(v, 2) for v in bb]}; others {others} (choose with --xref)")
    mb = page.mediabox
    return arr, bb, {"xref": xref, "other_pictures_on_layer": others, "page_mm": [page.rect.width * MM, page.rect.height * MM],
                     "page_pt": [page.rect.width, page.rect.height], "page_mediabox_pt": [mb.x0, mb.y0, mb.x1, mb.y1],
                     "page_rotation": page.rotation}


def opaque_box(rgba):
    """Pixel box (x0, y0, x1, y1, exclusive) of the opaque part; pictures often sit on a canvas with a
    transparent margin, so the frame is looked for at the edges of this box, not of the canvas."""
    a = rgba[..., 3] > 127
    cols = np.nonzero(a.any(axis=0))[0]
    rows = np.nonzero(a.any(axis=1))[0]
    if len(cols) == 0:
        raise SystemExit("the picture is fully transparent")
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def frame_guess(rgba, box, ppm, bleed_mm):
    """At each edge of the opaque box: how much of the edge is covered, the longest covered run (mm),
    and whether its outer bleed_mm is a streak band (colour stretched outward), measured a few pixels
    inside the edge."""
    a = rgba[..., 3] > 127
    x0, y0, x1, y1 = box
    e = 3
    k = max(3, int(round(0.8 * bleed_mm * ppm)))
    rgb = rgba[..., :3].astype(int)
    lines = {"left": a[y0:y1, x0 + e], "right": a[y0:y1, x1 - 1 - e], "top": a[y0 + e, x0:x1], "bottom": a[y1 - 1 - e, x0:x1]}
    cover = {k_: float(v.mean()) for k_, v in lines.items()}
    runs = {}
    for k_, v in lines.items():
        best = cur = 0
        for t in v:
            cur = cur + 1 if t else 0
            best = max(best, cur)
        runs[k_] = best / ppm

    def streak(block, axis):
        span = block.max(axis=axis) - block.min(axis=axis)
        return span.max(axis=-1) <= 4

    st = {}
    rows = a[y0:y1, x0 + e] & a[y0:y1, x0 + e + k]
    st["left"] = float(streak(rgb[y0:y1, x0 + e:x0 + e + k], 1)[rows].mean()) if rows.any() else 0.0
    rows = a[y0:y1, x1 - 1 - e] & a[y0:y1, x1 - 1 - e - k]
    st["right"] = float(streak(rgb[y0:y1, x1 - e - k:x1 - e], 1)[rows].mean()) if rows.any() else 0.0
    cols = a[y1 - 1 - e, x0:x1] & a[y1 - 1 - e - k, x0:x1]
    st["bottom"] = float(streak(rgb[y1 - e - k:y1 - e, x0:x1], 0)[cols].mean()) if cols.any() else 0.0
    cols = a[y0 + e, x0:x1] & a[y0 + e + k, x0:x1]
    st["top"] = float(streak(rgb[y0 + e:y0 + e + k, x0:x1], 0)[cols].mean()) if cols.any() else 0.0
    return cover, runs, st


HELP = """Sizes for PNG input:
  --width-mm   width of the WHOLE PNG canvas in mm (transparent margin included)
  --height-mm  height of the whole canvas in mm; give it when the pixels are not square
               (otherwise the height is width-mm x pixel height / pixel width)
  Without --width-mm the opaque part of the picture is taken to be 67 mm wide (65 mm frame + 1 mm
  bleed each side) when its left/right edges are stretched-colour bands, otherwise 65 mm.
Where the product frame is:
  by default the 65 mm frame is centred on the opaque part, and its bottom (or top) lies one bleed
  (1 mm) inside the opaque part when that edge is a bleed band.
  --frame-inset-mm L [R [B [T]]]  distances in mm from the canvas edges (left, right, bottom, top)
               to the product frame edges, when you know them (e.g. a 73 mm canvas with a 3 mm margin
               and a 1 mm bleed: 4). One value applies to left, right and bottom.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__ + "\n" + HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--layer")
    ap.add_argument("--width-mm", type=float, help="PNG: width of the whole canvas in mm (AI/PDF: taken from the file)")
    ap.add_argument("--height-mm", type=float, help="PNG: height of the whole canvas in mm (for pixels that are not square)")
    ap.add_argument("--frame-inset-mm", type=float, nargs="+", metavar="MM", help="canvas edge -> product frame edge: L [R [B [T]]]")
    ap.add_argument("--out")
    ap.add_argument("--list", action="store_true", help="only list the layers that hold pictures")
    ap.add_argument("--xref", type=int, help="which picture of the layer (when it holds several)")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    src = Path(a.input)
    is_png = src.suffix.lower() in (".png", ".tif", ".tiff", ".webp")
    if a.list:
        names, per = list_layers(src)
        print("layers:", names)
        for k, v in per.items():
            print(" ", k, v)
        return
    layer = a.layer or src.stem
    out = Path(a.out) if a.out else src.parent / f"{src.stem}_cutline"
    w = Work(out / "work" / layer)
    info = {}
    pc = cfg["product"]
    bleed = pc["bleed_mm"]
    if is_png:
        rgba = np.asarray(Image.open(src).convert("RGBA"))
        page_bb = None
    else:
        if not a.layer:
            raise SystemExit("--layer is needed for AI/PDF input (see --list)")
        rgba, page_bb, info = from_pdf(src, a.layer, a.xref, pc["art_width_with_bleed_mm"])
    H, W = rgba.shape[:2]
    # real size of the canvas: from the file, from --width-mm / --height-mm, or guessed below
    resampled = None
    if page_bb:
        size = (page_bb[2] - page_bb[0], page_bb[3] - page_bb[1])
    elif a.width_mm:
        size = (a.width_mm, a.height_mm if a.height_mm else a.width_mm * H / W)
    else:
        size = None
    if size:
        kx, ky = W / size[0], H / size[1]
        if abs(ky / kx - 1) > 5e-4:                    # pixels are not square: make them square
            H2 = int(round(size[1] * kx))
            rgba = np.asarray(Image.fromarray(rgba).resize((W, H2), Image.NEAREST))
            resampled = {"from_px": [W, H], "to_px": [W, H2], "px_per_mm_x": round(kx, 4), "px_per_mm_y": round(ky, 4)}
            print(f"note: pixels are not square ({kx:.4f} x {ky:.4f} px/mm); height resampled {H} -> {H2} px")
            H = H2
    box = opaque_box(rgba)
    ox0, oy0, ox1, oy1 = box
    ppm_guess = W / size[0] if size else (ox1 - ox0) / pc["art_width_with_bleed_mm"]
    cover, runs, streak = frame_guess(rgba, box, ppm_guess, bleed)
    has_bleed = max(streak["left"], streak["right"]) > 0.5
    if size:
        ppm = W / size[0]
    else:
        ppm = (ox1 - ox0) / (pc["art_width_with_bleed_mm"] if has_bleed else pc["art_width_without_bleed_mm"])
        print(f"note: no size given; the opaque part ({ox1 - ox0} px wide) is taken as "
              f"{pc['art_width_with_bleed_mm'] if has_bleed else pc['art_width_without_bleed_mm']} mm. Give --width-mm (whole canvas) if that is wrong.")
    Wmm, Hmm = W / ppm, H / ppm
    runs = {k: v * ppm_guess / ppm for k, v in runs.items()}
    min_run = cfg["draft"]["frame_min_run_mm"]
    inset = cfg["offset"]["inset_mm"]
    fw = pc["width_mm"]
    eff_bleed = bleed if has_bleed else 0.0
    bx0, by0, bx1, by1 = ox0 / ppm, oy0 / ppm, ox1 / ppm, oy1 / ppm          # opaque part, art mm
    if a.frame_inset_mm:
        v = list(a.frame_inset_mm)
        L_ = v[0]
        R_ = v[1] if len(v) > 1 else v[0]
        B_ = v[2] if len(v) > 2 else v[0]
        T_ = v[3] if len(v) > 3 else None
        fx0, fx1 = L_, Wmm - R_
        fy1 = Hmm - B_
        fy0 = T_
        near = 1.5                                           # the object must reach to within this of a frame edge
        frame_sides = {"left": bool(abs(bx0 - (fx0 - eff_bleed)) < near and runs["left"] >= min_run),
                       "right": bool(abs(bx1 - (fx1 + eff_bleed)) < near and runs["right"] >= min_run),
                       "bottom": bool(abs(by1 - (fy1 + eff_bleed)) < near and runs["bottom"] >= min_run),
                       "top": bool(fy0 is not None and abs(by0 - (fy0 - eff_bleed)) < near and runs["top"] >= min_run)}
        if abs((fx1 - fx0) - fw) > 0.05:
            print(f"WARN the frame from --frame-inset-mm is {fx1 - fx0:.3f} mm wide, not {fw} mm")
    else:
        frame_sides = {k: bool(runs[k] >= min_run and streak[k] > 0.5) if has_bleed else bool(runs[k] >= min_run) for k in runs}
        cx = (bx0 + bx1) / 2
        fx0, fx1 = cx - fw / 2, cx + fw / 2
        fy1 = by1 - eff_bleed
        fy0 = by0 + eff_bleed
        opaque_w = bx1 - bx0
        if abs(opaque_w - (fw + 2 * eff_bleed)) > 0.6:
            print(f"WARN the opaque part is {opaque_w:.2f} mm wide, not {fw + 2 * eff_bleed:.2f} mm (frame {fw} + bleed): "
                  "check the size, or give --width-mm (whole canvas) and --frame-inset-mm")
    if not frame_sides["bottom"]:
        fy1 = None
    if not frame_sides["top"]:
        fy0 = None
    frame_lines = {
        "left": round(fx0 - inset, 4) if frame_sides["left"] else None,
        "right": round(fx1 + inset, 4) if frame_sides["right"] else None,
        "bottom": round(fy1 + inset, 4) if fy1 is not None else None,
        "top": round(fy0 - inset, 4) if fy0 is not None else None,
    }
    Image.fromarray(rgba).save(w.p("art.png"))
    meta = {
        "source": str(src.resolve()), "layer": layer, "art_px": [W, H], "ppm": round(ppm, 5),
        "art_mm": [round(Wmm, 4), round(Hmm, 4)], "page_bbox_mm": [round(v, 4) for v in page_bb] if page_bb else None,
        "opaque_box_mm": [round(bx0, 3), round(by0, 3), round(bx1, 3), round(by1, 3)],
        "has_frame_bleed": bool(has_bleed), "frame_streak_share": {k: round(v, 2) for k, v in streak.items()},
        "opaque_share_on_edges": {k: round(v, 2) for k, v in cover.items()},
        "longest_run_on_edges_mm": {k: round(v, 1) for k, v in runs.items()}, "frame_sides": frame_sides,
        "frame_box": [round(fx0, 4), round(fy0, 4) if fy0 is not None else None, round(fx1, 4), round(fy1, 4) if fy1 is not None else None],
        "frame_lines": frame_lines, "out_dir": str(out.resolve()), "resampled_to_square_px": resampled, **info,
    }
    w.meta = meta
    write_json(w.meta_path, meta)
    print(f"layer {layer}: {W} x {H} px, {Wmm:.3f} x {Hmm:.3f} mm, {ppm:.3f} px/mm; opaque part {meta['opaque_box_mm']} mm")
    print(f"frame bleed: {has_bleed} (streak share {meta['frame_streak_share']})")
    print(f"frame sides: {frame_sides}  frame lines (art mm): {frame_lines}")
    if not any(frame_sides.values()):
        print("note: no frame side found. If the layer should reach the frame, check --width-mm / --frame-inset-mm.")
    print(f"work folder: {w.dir}")


if __name__ == "__main__":
    main()
