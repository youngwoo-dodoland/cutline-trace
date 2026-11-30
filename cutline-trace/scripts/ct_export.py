"""Step 5. Deliverables of one layer (rules 21-23): AI file, check picture, list.

Usage:
  python ct_export.py WORK_DIR [--out-dir DIR] [--config FILE]

Writes into the output folder (default: meta.json out_dir, i.e. <input>_cutline/):
  <layer>_cutline.ai     PDF-compatible AI file. For AI/PDF input it has the original page (artboard) size
                         and the picture and lines sit exactly where that layer's picture sits in the
                         original file (so lines can be pasted in place); for PNG input a new page of the
                         picture plus a margin. Each layer is both a PDF optional content group (read by
                         PDF programs and PyMuPDF) and an Illustrator layer (the file carries Illustrator's
                         own layer data, written in pure Python by ct_aifile.py, so Illustrator opens it
                         with the layers apart; no Illustrator is needed to write it):
                           <layer>            the picture
                           <layer>_line       the outline, not moved (rule 21)
                           <layer>_cut_A      plate A, thin pieces removed
                           <layer>_cut_A_thin plate A, thin pieces kept
                           <layer>_cut_B      plate B
                         lines are real cubic Bezier curves (c operators) and straight lines.
  <layer>_check.png      picture with the outline, plate A and plate B; red = vanished or thin in A,
                         purple = kept on the outline in B, orange = band or blob not followed
  <layer>_check_zoom.png zoomed views of every marked place (when there are any)
  <layer>_list.md        the marked places with position and width in mm (and <layer>_list.json)
Then it reads the AI file back with PyMuPDF and prints the layers and segment kinds it finds.
"""
import sys
sys.dont_write_bytecode = True

sys.path.insert(0, __import__("os").path.dirname(__file__))
from ct_common import View, Work, bez_pt, font, item_boxes, label, load_config, placement, read_json, say, wrap_text, write_json  # noqa: E402
import ct_aifile  # noqa: E402

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PT = 72.0 / 25.4


def write_ai(w, O, P, cfg, out_path):
    import pymupdf
    layer = w.meta["layer"]
    st = cfg["style"]
    Wmm, Hmm = w.meta["art_mm"]
    pw, ph, place = placement(w.meta, cfg)
    doc = pymupdf.open()
    page = doc.new_page(width=pw, height=ph)
    names = [layer, f"{layer}_line", f"{layer}_cut_A", f"{layer}_cut_A_thin", f"{layer}_cut_B"]
    oc = {n: doc.add_ocg(n, on=True) for n in names}

    def T(p):
        return pymupdf.Point(*place(p[0], p[1]))

    x0, y0 = place(0.0, 0.0)
    x1, y1 = place(Wmm, Hmm)
    page.insert_image(pymupdf.Rect(x0, y0, x1, y1), filename=str(w.p("art.png")), oc=oc[layer], keep_proportion=False)

    def stroke(rings, sty, ocx):
        dashes = None
        if sty.get("dash"):
            dashes = "[" + " ".join(f"{v:g}" for v in sty["dash"]) + "] 0"
        for ring in rings:
            if not ring:
                continue
            sh = page.new_shape()
            for sg in ring:
                p = sg["p"]
                if sg["t"] == "l":
                    sh.draw_line(T(p[0]), T(p[1]))
                else:
                    sh.draw_bezier(T(p[0]), T(p[1]), T(p[2]), T(p[3]))
            sh.finish(color=tuple(sty["rgb"]), width=sty["width_pt"], closePath=True, dashes=dashes, lineJoin=0, oc=ocx)
            sh.commit()

    stroke([O["outer"]] + [h["path"] for h in O["holes"]], st["line"], oc[f"{layer}_line"])
    for key, sty in (("A", "cut_A"), ("A_thin", "cut_A_thin"), ("B", "cut_B")):
        rings = []
        for piece in P[key]:
            rings += [piece["outer"]] + piece["holes"]
        stroke(rings, st[sty], oc[f"{layer}_{'cut_' + key if key != 'A_thin' else 'cut_A_thin'}"])
    # the picture: put its drawing inside the layer's marked content too (insert_image only tags the XObject)
    res = doc.xref_get_key(page.xref, "Resources")
    res_xref = int(res[1].split()[0]) if res[0] == "xref" else page.xref
    doc.xref_set_key(res_xref, "Properties/MCart", f"{oc[layer]} 0 R")
    for x in page.get_contents():
        body = doc.xref_stream(x)
        if b" Do" in body and b"BDC" not in body:
            doc.update_stream(x, b"/OC /MCart BDC\n" + body + b"\nEMC\n")
            break
    # layer list from top to bottom as Illustrator shows it: cut layers first, picture last
    cat = doc.pdf_catalog()
    order = " ".join(f"{oc[n]} 0 R" for n in reversed(names))
    doc.xref_set_key(cat, "OCProperties/D/Order", f"[{order}]")
    # Illustrator's own layer data (bottom layer first); points with y down from the page top
    def pt_ring(ring):
        return [{"t": s_["t"], "p": [list(place(q[0], q[1])) for q in s_["p"]]} for s_ in ring]

    def rings_of(key):
        if key == "line":
            rs = [O["outer"]] + [h["path"] for h in O["holes"]]
        else:
            rs = [r for piece in P[key] for r in [piece["outer"]] + piece["holes"]]
        return [pt_ring(r) for r in rs if r]

    art = Image.open(w.p("art.png")).convert("RGBA")
    white = Image.new("RGBA", art.size, (255, 255, 255, 255))
    white.alpha_composite(art)                       # the AI raster has no alpha: transparent parts show white
    ai_layers = [{"name": layer, "raster": (white.convert("RGB").tobytes(), art.width, art.height, x0, y0, x1 - x0, y1 - y0)}]
    for key, sty, name in (("line", "line", f"{layer}_line"), ("A", "cut_A", f"{layer}_cut_A"),
                           ("A_thin", "cut_A_thin", f"{layer}_cut_A_thin"), ("B", "cut_B", f"{layer}_cut_B")):
        s_ = st[sty]
        ai_layers.append({"name": name, "rings": rings_of(key), "rgb": tuple(s_["rgb"]), "width": s_["width_pt"], "dash": s_.get("dash", [])})
    header, body = ct_aifile.ai_text(page.rect.width, page.rect.height, ai_layers, title=f"{layer} cutline")
    ct_aifile.attach(doc, page, header, body)
    doc.set_metadata({"title": f"{layer} cutline", "creator": "cutline-trace", "producer": "cutline-trace (PyMuPDF)"})
    doc.save(str(out_path), garbage=3, deflate=True)
    doc.close()
    return names


def verify_ai(path):
    import pymupdf
    doc = pymupdf.open(str(path), filetype="pdf")
    page = doc[0]
    per = {}
    for d in page.get_drawings():
        lay = d.get("layer") or "?"
        k = per.setdefault(lay, {"paths": 0, "l": 0, "c": 0, "re": 0, "qu": 0})
        k["paths"] += 1
        for it in d["items"]:
            k[it[0]] = k.get(it[0], 0) + 1
    imgs = [e[2] for e in page.get_bboxlog(layers=True) if "image" in e[0]]
    ocgs = [v.get("name") for v in doc.get_ocgs().values()]
    ai_layers = []
    if ct_aifile.has_private(doc, page):
        import re
        px = int(doc.xref_get_key(page.xref, "PieceInfo/Illustrator/Private")[1].split()[0])
        keys = sorted([k for k in doc.xref_get_keys(px) if k.startswith("AIPrivateData")], key=lambda k: int(k[13:]))
        text = b"".join(doc.xref_stream(int(doc.xref_get_key(px, k)[1].split()[0])) for k in keys)
        names = re.findall(rb"\n\(([^)]*)\) Ln\n", text)
        chunks = text.split(b"%AI5_BeginLayer")[1:]
        for nm, ch in zip(names, chunks):
            ai_layers.append({"name": nm.decode("latin-1"), "curves": len(re.findall(rb" C\n", ch)), "lines": len(re.findall(rb" L\n", ch)),
                              "raster": b"%AI5_BeginRaster" in ch})
    img_boxes = {}
    for e, i in zip([e for e in page.get_bboxlog(layers=True) if "image" in e[0]], page.get_image_info()):
        img_boxes.setdefault(e[2], []).append([round(v, 3) for v in i["bbox"]])
    return {"ocgs": ocgs, "drawings_per_layer": per, "image_layers": imgs, "illustrator_layers": ai_layers,
            "page_mm": [round(page.rect.width / PT, 2), round(page.rect.height / PT, 2)],
            "page_pt": [round(page.rect.width, 3), round(page.rect.height, 3)], "image_bbox_pt": img_boxes}


# ----------------------------------------------------------------------------- check picture and list

def frame_pos(meta, at):
    fb = meta.get("frame_box") or [None, None, None, None]
    x0, _, _, y1 = fb
    out = {}
    if x0 is not None:
        out["x_from_frame_left"] = round(at[0] - x0, 2)
    if y1 is not None:
        out["y_up_from_frame_bottom"] = round(y1 - at[1], 2)
    return out


def marks(w, P, J):
    L = P["list"]
    out = []
    for i, r in enumerate(L["A_vanished"]):
        out.append(("A", say(f"A 사라짐 {i + 1}", f"A vanished {i + 1}"), r["box"], (220, 0, 0, 255), say("폭", "w") + f" {r['width_mm']}"))
    for i, r in enumerate(L["A_thin_pieces"]):
        out.append(("A", say(f"A 가는 조각 {i + 1}", f"A thin {i + 1}"), r["box"], (220, 0, 0, 255), say("폭", "w") + f" {r['width_mm']}"))
    for r in L["B_kept_objects"]:
        out.append(("B", say("B 남김: ", "B kept: ") + label(r["name"]), r["box"], (140, 40, 205, 255), say("폭", "w") + f" {r['width_mm']}"))
    for r in L.get("B_unassigned_narrow_parts", []):
        out.append(("W", say("B 확인 필요(대상 미지정)", "B check: no object"), r["box"], (230, 120, 0, 255), say("폭", "w") + f" {r['width_mm']}"))
    for key, tag in (("A_islands", "A"), ("B_islands", "B")):
        for i, r in enumerate(L.get(key, [])):
            out.append(("W", say(f"{tag} 떨어진 조각 {i + 1}", f"{tag} cut-off piece {i + 1}"), r["box"], (230, 120, 0, 255), say("폭", "w") + f" {r['width_mm']}"))
    for r in (J or {}).get("review", []):
        for bx in item_boxes(r):
            out.append(("R", say("확인 필요: ", "check: ") + label(r.get("name", "")), bx, (0, 150, 190, 255), ""))
    for r in L.get("ignored", []):
        for bx in item_boxes(r):
            out.append(("I", say("안 따름: ", "not followed: ") + label(r["name"]), bx, (255, 140, 0, 255), ""))
    return out


def draw_check(w, O, P, J, cfg, out_png, out_zoom):
    rgba = w.art_rgba()
    Wmm, Hmm = w.meta["art_mm"]
    s = min(2200 / (Wmm + 2), 1600 / (Hmm + 2))
    v = View(rgba, w.ppm, -1, -1, Wmm + 1, Hmm + 1, s, fade=0.35)
    lw = max(2, int(round(s * 0.07)))

    def lines(v, lw):
        v.path(O["outer"], (0, 160, 70, 255), w=lw)
        for h in O["holes"]:
            v.path(h["path"], (0, 160, 70, 255), w=lw)
        for piece in P["A_thin"]:
            for ring in [piece["outer"]] + piece["holes"]:
                v.path(ring, (0, 170, 250, 200), w=max(1, lw - 1))
        for piece in P["B"]:
            for ring in [piece["outer"]] + piece["holes"]:
                v.path(ring, (140, 40, 205, 255), w=lw)
        for piece in P["A"]:
            for ring in [piece["outer"]] + piece["holes"]:
                v.path(ring, (0, 84, 224, 255), w=lw)

    lines(v, lw)
    mk = marks(w, P, J)
    d = ImageDraw.Draw(v.cv)
    f = font(16)
    for kind, label, bx, col, extra in mk:
        if kind == "I":
            continue
        a, b = v.T(bx[:2]), v.T(bx[2:])
        d.rectangle([a[0] - 6, a[1] - 6, b[0] + 6, b[1] + 6], outline=col, width=3)
        ty = a[1] - 26 if kind in ("B", "R") else b[1] + 8      # B and review labels above the box, A labels below
        tx = a[0]
        tw_ = d.textlength(f"{label} {extra}", font=f)
        tx = min(tx, img_w - tw_ - 4) if (img_w := v.W) else tx
        d.text((tx, ty), f"{label} {extra}", fill=col, font=f,
               stroke_width=3, stroke_fill=(255, 255, 255))
    for kind, label, bx, col, extra in mk:
        if kind != "I":
            continue
        a, b = v.T(bx[:2]), v.T(bx[2:])
        for x in range(int(a[0]), int(b[0]), 14):
            d.line([(x, a[1]), (min(x + 7, b[0]), a[1])], fill=col, width=2)
            d.line([(x, b[1]), (min(x + 7, b[0]), b[1])], fill=col, width=2)
    img = v.finish()
    f2 = font(18)
    layer = w.meta["layer"]
    sm = P["summary"]
    items = [((0, 160, 70), say("테두리 선(옮기지 않음)", "outline (not moved)")), ((0, 84, 224), say("A판(가는 조각 지움)", "plate A (thin removed)")), ((0, 170, 250), say("A판(가는 조각 남김)", "plate A (thin kept)")),
             ((140, 40, 205), say("B판", "plate B")), ((220, 0, 0), say("A에서 사라짐·가늘어짐", "vanished / thin in A")), ((255, 140, 0), say("따라가지 않은 번진 띠·덩어리", "band or blob not followed"))]
    if any(m_[0] == "W" for m_ in mk):
        items.append(((230, 120, 0), say("떨어진 조각·대상 미지정", "cut-off piece / no object")))
    if any(m_[0] == "R" for m_ in mk):
        items.append(((0, 150, 190), say("확인 필요", "please check")))
    summary = say(f"{layer}  A판 폭 {sm['A_width_mm']} mm · A 사라진 곳 {sm['vanished_in_A']} · A 가는 조각 {sm['thin_pieces_in_A']} · "
                  f"B 남긴 대상 {sm['kept_in_B']} · 구멍 {len(P['list']['holes_cut'])}개 · 눈금 mm(그림 왼쪽 위 기준)",
                  f"{layer}  plate A width {sm['A_width_mm']} mm · vanished in A {sm['vanished_in_A']} · thin in A {sm['thin_pieces_in_A']} · "
                  f"kept in B {sm['kept_in_B']} · holes {len(P['list']['holes_cut'])} · rulers in mm from the picture's top-left")
    # lay the legend out in as many rows as the picture width needs (nothing is cut off at the right)
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    room = img.width - 14
    rows, cur, x = [], [], 14
    for col, t in items:
        wd = 34 + int(probe.textlength(t, font=f2)) + 24
        if cur and x + wd > room:
            rows.append(cur)
            cur, x = [], 14
        cur.append((x, col, t))
        x += wd
    if cur:
        rows.append(cur)
    sum_lines = wrap_text(probe, summary, f2, room - 14)
    row_h, line_h = 28, 26
    legend_h = 10 + row_h * len(rows) + 8 + line_h * len(sum_lines) + 10
    full = Image.new("RGBA", (img.width, img.height + legend_h), (255, 255, 255, 255))
    full.alpha_composite(img, (0, legend_h))
    d = ImageDraw.Draw(full)
    y = 10
    for row in rows:
        for x, col, t in row:
            d.rectangle([x, y + 6, x + 28, y + 16], fill=col)
            d.text((x + 34, y), t, fill=(20, 20, 20), font=f2)
        y += row_h
    y += 8
    for t in sum_lines:
        d.text((14, y), t, fill=(20, 20, 20), font=f2)
        y += line_h
    full.convert("RGB").save(out_png)
    zoom = [m_ for m_ in mk if m_[0] != "I"]
    if zoom:
        tiles = []
        for kind, label, bx, col, extra in zoom[:16]:
            cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
            hw = max(2.5, (bx[2] - bx[0]) / 2 + 1.2)
            hh = max(2.0, (bx[3] - bx[1]) / 2 + 1.2)
            sc = min(110, 600 / (2 * hw), 450 / (2 * hh))
            zv = View(rgba, w.ppm, cx - hw, cy - hh, cx + hw, cy + hh, sc, fade=0.25)
            lines(zv, 2)
            zi = zv.finish()
            ft = font(18)
            probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
            tl = wrap_text(probe, f"{label} {extra}".strip(), ft, zi.width - 12)      # whole title, on more lines if needed
            head = 8 + 24 * len(tl)
            canvas = Image.new("RGBA", (zi.width, zi.height + head), (255, 255, 255, 255))
            canvas.alpha_composite(zi, (0, head))
            dd = ImageDraw.Draw(canvas)
            for li, t in enumerate(tl):
                dd.text((6, 4 + 24 * li), t, fill=col, font=ft)
            tiles.append(canvas)
        cols = 3
        tw = max(t.width for t in tiles)
        th = max(t.height for t in tiles)
        rows = math.ceil(len(tiles) / cols)
        sheet = Image.new("RGBA", (cols * (tw + 10) + 10, rows * (th + 10) + 10), (255, 255, 255, 255))
        for i, t in enumerate(tiles):
            sheet.alpha_composite(t, (10 + (i % cols) * (tw + 10), 10 + (i // cols) * (th + 10)))
        sheet.convert("RGB").save(out_zoom)
        return True
    return False


def write_list(w, O, P, J, cfg, path_md, path_json):
    meta = w.meta
    L = P["list"]
    sm = P["summary"]
    layer = meta["layer"]
    rows = []

    def pos(r):
        fp = frame_pos(meta, r["at"])
        s = f"x {r['at'][0]}, y {r['at'][1]}"
        if fp:
            s += " (" + ", ".join(f"{'틀 왼쪽에서' if k.startswith('x') else '틀 아래에서 위로'} {v}" for k, v in fp.items()) + ")"
        return s

    md = [f"# {layer} 선따기 목록", "",
          f"- 원본: `{Path(meta['source']).name}` 레이어 `{layer}`",
          f"- 그림 크기 {meta['art_mm'][0]} x {meta['art_mm'][1]} mm, {meta['ppm']} px/mm. 자리는 mm이고 그림 왼쪽 위가 0, y는 아래로 커진다. 괄호 안은 제품 틀 기준이다.",
          f"- A판 폭 {sm['A_width_mm']} mm (틀 {cfg['product']['width_mm']} mm), A판 조각 {sm['A_pieces']}개, B판 조각 {sm['B_pieces']}개",
          f"- 테두리 선 기준점 10 mm당 {O['report']['nodes_per_10mm_all']}개, 실제 테두리 근거와의 어긋남 중앙값 {O['report']['deviation_to_evidence_mm']['median']} mm, 95% {O['report']['deviation_to_evidence_mm']['p95']} mm", ""]
    md.append("## A판에서 사라지는 곳 (규칙 17)")
    md += [f"- {i + 1}. {pos(r)}, 폭 {r['width_mm']} mm, 넓이 {r['area_mm2']} mm²" for i, r in enumerate(L["A_vanished"])] or ["- 없음"]
    md.append("")
    md.append("## A판에서 0.7 mm보다 가늘게 남는 조각 (규칙 20: cut_A는 지움, cut_A_thin은 남김)")
    md += [f"- {i + 1}. {pos(r)}, 폭 {r['width_mm']} mm" for i, r in enumerate(L["A_thin_pieces"])] or ["- 없음"]
    md.append("")
    md.append("## B판에서 테두리 그대로 남긴 대상 (규칙 18, 19)")
    md += [f"- {r['name']} ({r['group']}): {pos(r)}, 폭 {r['width_mm']} mm, {'가늘어서 남김' if r['triggered'] else '같은 종류라서 함께 남김'}" for r in L["B_kept_objects"]] or ["- 없음"]
    if L.get("B_unassigned_narrow_parts"):
        md.append("")
        md.append("## 확인 필요: 대상으로 지정하지 않은 가는 부분")
        md += [f"- {pos(r)}, 폭 {r['width_mm']} mm" for r in L["B_unassigned_narrow_parts"]]
    if L.get("corner_tips"):
        md.append("")
        md.append("## 뾰족한 모서리 끝 (대상이 아니라서 B판에서도 옮김)")
        md += [f"- {pos(r)}, 폭 {r['width_mm']} mm" for r in L["corner_tips"]]
    md.append("")
    md.append("## 구멍 (규칙 4, 16)")
    md += [f"- 뚫음: {r['name']} {pos(r)}, 좁은 쪽 {r['narrow_mm']} mm, 칼선은 {r['grown_by_mm']} mm 커짐" for r in L["holes_cut"]] or ["- 뚫은 구멍 없음"]
    md += [f"- 안 뚫음: {r.get('name')} 좁은 쪽 {r.get('narrow_mm')} mm ({r.get('why')})" for r in L["holes_not_cut"]]
    md.append("")
    if L.get("A_islands") or L.get("B_islands"):
        md.append("## 확인 필요: 옮긴 뒤 본체와 떨어진 조각")
        md += [f"- A판 {i + 1}. {pos(r)}, 넓이 {r['area_mm2']} mm², 폭 {r['width_mm']} mm" for i, r in enumerate(L.get("A_islands", []))]
        md += [f"- B판 {i + 1}. {pos(r)}, 넓이 {r['area_mm2']} mm², 폭 {r['width_mm']} mm" for i, r in enumerate(L.get("B_islands", []))]
        md.append("")
    md.append("## 확인 필요 (에이전트가 판단을 확정하지 못한 곳)")
    rv = (J or {}).get("review", [])
    md += [f"- {r.get('name', '')}: 범위 {'; '.join(str(b) for b in item_boxes(r))} — {r.get('why', '')}" for r in rv] or ["- 없음"]
    md.append("")
    md.append("## 따라가지 않은 번진 띠·덩어리 (규칙 2)")
    md += [f"- {r['name']}: 범위 {'; '.join(str(b) for b in item_boxes(r)) or '-'} — {r.get('why', '')}" for r in L.get("ignored", [])] or ["- 없음"]
    if J.get("notes"):
        md.append("")
        md.append("## 판단 메모")
        md += [f"- {n}" for n in J["notes"]]
    Path(path_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    write_json(path_json, {"layer": layer, "summary": sm, "list": L, "review": (J or {}).get("review", []), "outline_report": O["report"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--out-dir")
    ap.add_argument("--judgement", default="judgement.json")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    w = Work(a.work)
    O = read_json(w.p("outline.json"))
    P = read_json(w.p("plates.json"))
    J = read_json(w.p(a.judgement)) if w.p(a.judgement).exists() else {}
    out = Path(a.out_dir or w.meta["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    layer = w.meta["layer"]
    ai = out / f"{layer}_cutline.ai"
    names = write_ai(w, O, P, cfg, ai)
    chk = verify_ai(ai)
    write_json(w.p("ai_check.json"), chk)
    has_zoom = draw_check(w, O, P, J, cfg, out / f"{layer}_check.png", out / f"{layer}_check_zoom.png")
    write_list(w, O, P, J, cfg, out / f"{layer}_list.md", out / f"{layer}_list.json")
    print(f"AI: {ai}")
    print(f"   layers (OCG): {chk['ocgs']}")
    for k, v in chk["drawings_per_layer"].items():
        print(f"   {k}: {v}")
    print(f"   picture on layer: {chk['image_layers']}")
    ok = all(n in chk["ocgs"] for n in names) and all(chk["drawings_per_layer"].get(n, {}).get("c", 0) > 0 for n in names[1:] if chk["drawings_per_layer"].get(n))
    print(f"   layers split and curves present: {ok}")
    if w.meta.get("page_bbox_mm") and w.meta.get("page_pt"):
        want = [round(v * PT, 3) for v in w.meta["page_bbox_mm"]]
        got = chk["image_bbox_pt"].get(layer, [[None] * 4])[0]
        same_page = abs(chk["page_pt"][0] - w.meta["page_pt"][0]) < 0.01 and abs(chk["page_pt"][1] - w.meta["page_pt"][1]) < 0.01
        same_pic = None not in got and max(abs(a_ - b_) for a_, b_ in zip(want, got)) < 0.01
        print(f"   same page as the original ({chk['page_pt']} pt): {same_page}; picture where it was on the original page "
              f"(original {want} pt, here {got} pt): {same_pic}")
    print(f"check: {out / (layer + '_check.png')}" + (f", {out / (layer + '_check_zoom.png')}" if has_zoom else ""))
    print(f"list: {out / (layer + '_list.md')}")


if __name__ == "__main__":
    main()
