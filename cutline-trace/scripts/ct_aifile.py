"""Pure-Python Illustrator layers for a PDF-compatible AI file.

A PDF-compatible .ai file is a PDF whose page carries a /PieceInfo /Illustrator /Private dictionary.
Illustrator reads its layers from the text in the AIPrivateData streams (Illustrator's own AI
format); other programs read the ordinary PDF content. When that dictionary is missing, Illustrator
opens the file as a plain PDF and puts everything in one layer.

This module writes a small AI-format text (header, empty setup, one %AI5_BeginLayer block per layer
with stroked Bezier paths or one RGB raster) and attaches it to a PyMuPDF page. No Illustrator is
needed. Checked by opening results in Illustrator 30.8.2 on Windows (layer names and order, paths,
curved points, stroke colours and dashes, raster position and size on the artboard).

Coordinates given to this module are points with y measured DOWN from the top-left corner of the page.
In the AI text Illustrator then expects (x, -y): the artboard it builds for this file runs from
y = 0 down to y = -height.
"""
from __future__ import annotations

import time

import numpy as np

_HL = [(79, 128, 255), (255, 79, 79), (79, 255, 79), (79, 79, 255), (255, 79, 255), (255, 170, 0)]


def _num(v, nd=4):
    s = f"{float(v):.{nd}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _ps_string(s):
    s = "".join(c if 32 <= ord(c) < 127 else "_" for c in str(s))
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _cmyk(r, g, b):
    k = 1 - max(r, g, b)
    if k >= 1:
        return 0.0, 0.0, 0.0, 1.0
    return (1 - r - k) / (1 - k), (1 - g - k) / (1 - k), (1 - b - k) / (1 - k), k


def ai_text(width_pt, height_pt, layers, title="cutline"):
    """layers (bottom first): dicts with "name" and either
         "raster": (rgb_bytes, px_w, px_h, x_pt, y_pt_top, w_pt, h_pt)
       or
         "rings": [closed path, ...]  path = list of segments in pt (y down):
                  {"t": "l", "p": [p0, p1]} | {"t": "c", "p": [p0, p1, p2, p3]}
         "rgb": (r, g, b) 0..1, "width": pt, "dash": [on, off, ...]
    Returns (header_bytes, body_bytes)."""
    W, H = float(width_pt), float(height_pt)
    hdr = [
        "%!PS-Adobe-3.0 ", "%%Creator: Adobe Illustrator(R) 24.0", "%%AI8_CreatorVersion: 24.0.0",
        "%%For: (cutline-trace) ()", f"%%Title: ({_ps_string(title)})", f"%%CreationDate: {time.strftime('%m/%d/%Y %I:%M %p')}",
        "%%Canvassize: 16383", f"%%BoundingBox: 0 {int(np.floor(-H))} {int(np.ceil(W))} 0", f"%%HiResBoundingBox: 0 {_num(-H)} {_num(W)} 0",
        "%%DocumentProcessColors: Cyan Magenta Yellow Black", "%AI5_FileFormat 14.0", "%AI12_BuildNumber: 7",
        "%AI3_ColorUsage: Color", "%AI3_IncludePlacedImages", "%AI7_ImageSettings: 1", f"%AI3_Cropmarks: 0 0 {_num(W)} {_num(H)}",
        f"%AI3_TemplateBox: {_num(W / 2)} {_num(H / 2)} {_num(W / 2)} {_num(H / 2)}", f"%AI3_TileBox: 0 0 {_num(W)} {_num(H)}",
        "%AI3_DocumentPreview: None", "%AI5_ArtSize: 14400 14400", "%AI5_RulerUnits: 1", "%AI24_LargeCanvasScale: 1",
        "%AI9_ColorModel: 1", "%AI5_ArtFlags: 0 0 0 1 0 0 1 0 0", "%AI5_TargetResolution: 800", f"%AI5_NumLayers: {len(layers)}",
        f"%AI5_OpenViewLayers: {'7' * len(layers)}", "%AI9_Flatten: 1", "%%EndComments"]
    head = ("\n".join(hdr) + "\n").encode("latin-1")
    out = [head, b"%%BeginProlog\n%%EndProlog\n%%BeginSetup\n%%EndSetup\n"]

    def P(p):
        return f"{_num(p[0])} {_num(-p[1])}"

    for i, L in enumerate(layers):
        r, g, b = _HL[i % len(_HL)]
        out.append((f"%AI5_BeginLayer\n1 1 1 1 0 0 1 {i} {r} {g} {b} 0 50 0 Lb\n({_ps_string(L['name'])}) Ln\n0 AE\n0 A\n0 Xw\n").encode("latin-1"))
        if "raster" in L:
            data, w, h, x, ytop, wpt, hpt = L["raster"]
            m = f"[ {_num(wpt / w, 8)} 0 0 {_num(hpt / h, 8)} {_num(x)} {_num(-ytop)} ]"
            # the six-number form "bits type alpha reserved binary mask" (AI8 style); with the longer form
            # of newer files Illustrator ignored scales below 1 (tested)
            out.append((f"0 1 0 0 0 Xy\n0 J 0 j 1 w 10 M []0 d\n0 XR\n%AI5_File:\n%AI5_BeginRaster\n() 1 XG\n"
                        f"{m} {w} {h} 0 Xh\n{m} 0 0 {w} {h} {w} {h} 8 3 0 0 1 0\n%%BeginData: {len(data) + 3}\nXI\n").encode("latin-1"))
            out.append(data)
            out.append(b"%%EndData\nXH\n%AI5_EndRaster\nN\n")
        else:
            rr, gg, bb = L["rgb"]
            c, mm, yy, k = _cmyk(rr, gg, bb)
            dash = " ".join(_num(v) for v in L.get("dash", []))
            t = ["0 R", f"{_num(c)} {_num(mm)} {_num(yy)} {_num(k)} {_num(rr)} {_num(gg)} {_num(bb)} XA", "0 1 0 0 0 Xy",
                 f"0 J 0 j {_num(L['width'])} w 10 M [{dash}]0 d", "0 XR"]
            for ring in L["rings"]:
                if not ring:
                    continue
                t.append(f"{P(ring[0]['p'][0])} m")
                for s in ring:
                    if s["t"] == "l":
                        t.append(f"{P(s['p'][1])} L")
                    else:
                        t.append(f"{P(s['p'][1])} {P(s['p'][2])} {P(s['p'][3])} C")
                t.append("s")
            out.append(("\n".join(t) + "\n").encode("latin-1"))
        out.append(b"LB\n%AI5_EndLayer--\n")
    out.append(b"%%PageTrailer\ngsave annotatepage grestore showpage\n%%Trailer\n%%EOF\n")
    return head, b"".join(out)


def attach(doc, page, header, body, chunk=65536):
    """Put the AI text into the page's /PieceInfo /Illustrator /Private dictionary (PyMuPDF objects).
    Both LastModified stamps are equal, so Illustrator takes the private data as current."""
    stamp = time.strftime("D:%Y%m%d%H%M%S+00'00'", time.gmtime())

    def stream(data):
        x = doc.get_new_xref()
        doc.update_object(x, "<<>>")
        doc.update_stream(x, data, compress=True)
        return x

    mx = stream(header)
    parts = [stream(body[i:i + chunk]) for i in range(0, len(body), chunk)]
    keys = " ".join(f"/AIPrivateData{i + 1} {x} 0 R" for i, x in enumerate(parts))
    px = doc.get_new_xref()
    doc.update_object(px, f"<< /AIMetaData {mx} 0 R {keys} /ContainerVersion 12 /CreatorVersion 24 /NumBlock {len(parts)} /RoundtripVersion 24 >>")
    ix = doc.get_new_xref()
    doc.update_object(ix, f"<< /LastModified ({stamp}) /Private {px} 0 R >>")
    doc.xref_set_key(page.xref, "PieceInfo", f"<< /Illustrator {ix} 0 R >>")
    doc.xref_set_key(page.xref, "LastModified", f"({stamp})")
    return len(parts)


def has_private(doc, page):
    t, v = doc.xref_get_key(page.xref, "PieceInfo/Illustrator/Private")
    return t != "null"
