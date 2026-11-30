"""Self-test with a drawn test picture (simple shapes, no product art): runs every step and checks the results.

Usage:
  python ct_selftest.py OUT_DIR

Draws a 67 x 40 mm layer at 20 px/mm: a wall across the whole width with a 1 mm frame bleed on the
left, right and bottom, a tower with a 1 mm wide spire on top, an arch-shaped hole, and a 0.5 mm band
of edge colour stretched outward all around (the kind of band rule 2 says not to follow). Then it
writes a judgement for it, runs ct_extract, ct_survey, ct_fit, ct_plates and ct_export, and checks:
  - the outline lies on the drawn edges, not on the band (max corner error < 0.1 mm)
  - plate A is exactly the product width (65.0 mm)
  - the spire vanishes in plate A and is kept whole in plate B
  - the AI file has the five layers as PDF layers and as Illustrator layers, with curves
Prints PASS or FAIL for each check. Exit status 0 when everything passes.
"""
import sys
sys.dont_write_bytecode = True
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
PPM = 20.0


def draw(path):
    W, H = int(67 * PPM), int(40 * PPM)
    yy, xx = np.mgrid[0:H, 0:W]
    x, y = (xx + 0.5) / PPM, (yy + 0.5) / PPM
    wall = (y >= 15)
    tower = (x >= 28) & (x <= 36) & (y >= 6)
    spire = (x >= 31.5) & (x <= 32.5) & (y >= 2)
    hole = (((x - 16) ** 2 + (y - 28) ** 2 <= 36) & (y <= 28)) | ((x >= 10) & (x <= 22) & (y >= 28) & (y <= 34))
    obj = (wall | tower | spire) & ~hole
    rng = np.random.default_rng(7)
    rgb = np.zeros((H, W, 3), np.float32)
    rgb[wall] = (226, 196, 150)
    rgb[tower] = (170, 170, 180)
    rgb[spire] = (70, 70, 90)
    rgb += rng.normal(0, 9, rgb.shape)                       # texture, so a stretched band can be told apart
    rgb = np.clip(rgb, 0, 255)
    # 0.5 mm band: edge colour stretched outward (around the top and into the hole)
    dist, (iy, ix) = ndi.distance_transform_edt(~obj, return_indices=True)
    band = (~obj) & (dist <= 0.5 * PPM)
    rgb[band] = rgb[iy[band], ix[band]]
    alpha = (obj | band).astype(np.uint8) * 255
    # frame: the picture is 67 mm wide; the outer 1 mm on the left, right and bottom repeats the edge column/row
    b = int(PPM)
    rgb[:, :b] = rgb[:, b:b + 1]
    rgb[:, W - b:] = rgb[:, W - b - 1:W - b]
    alpha[:, :b] = alpha[:, b:b + 1]
    alpha[:, W - b:] = alpha[:, W - b - 1:W - b]
    rgb[H - b:] = rgb[H - b - 1:H - b]
    alpha[H - b:] = alpha[H - b - 1:H - b]
    Image.fromarray(np.dstack([rgb.astype(np.uint8), alpha])).save(path)


JUDGEMENT = {
    "layer": "test_layer", "style": "structure",
    "frame": {"left": True, "right": True, "bottom": True, "top": False},
    "outer": [[0.0, 40.0, "F"], [0.0, 15.0, "L"], [28.0, 15.0, "L"], [28.0, 6.0, "L"], [31.5, 6.0, "L"], [31.5, 2.0, "L"],
              [32.5, 2.0, "L"], [32.5, 6.0, "L"], [36.0, 6.0, "L"], [36.0, 15.0, "L"], [67.0, 15.0, "F"], [67.0, 40.0, "F"]],
    "holes": [{"name": "arch", "cut": True, "path": [[10.0, 34.0, "L"], [10.0, 28.0, "A", {"via": [[16.0, 22.0]], "trim": 0.3}],
                                                      [22.0, 28.0, "L"], [22.0, 34.0, "L"]]}],
    "ignored": [{"name": "시험용 번진 띠", "box": [0, 1.5, 67, 15], "why": "0.5 mm 늘린 색 띠"}],
    "objects": [{"name": "첨탑", "group": "첨탑", "box": [31.0, 1.5, 33.0, 6.0]}],
    "accept_thin": [],
}
TRUE_CORNERS = [(28, 15), (28, 6), (31.5, 6), (31.5, 2), (32.5, 2), (32.5, 6), (36, 6), (36, 15)]

# test 2: a canvas with a transparent 3 mm margin, pixels not square (16 px/mm across, 15 px/mm down),
# a wall with a big window in the middle (one inside point of its outline falls into the window)
C2W, C2H, PX, PY = 73.0, 50.0, 16.0, 15.0
SPIRE_TIP = (34.0, 3.0)


def draw2(path):
    W, H = int(C2W * PX), int(C2H * PY)
    yy, xx = np.mgrid[0:H, 0:W]
    x, y = (xx + 0.5) / PX, (yy + 0.5) / PY
    wall = (x >= 4) & (x <= 69) & (y >= 10) & (y <= 46)
    hole = (x >= 15) & (x <= 58) & (y >= 18) & (y <= 40)
    # a sharp spire on the wall: 2 mm wide at y 10, tip at (34, 3) (narrower than 0.6 mm in its top 2.1 mm)
    spire = (y >= SPIRE_TIP[1]) & (y <= 10.2) & (np.abs(x - SPIRE_TIP[0]) <= (y - SPIRE_TIP[1]) / 7.0)
    obj = (wall & ~hole) | spire
    rng = np.random.default_rng(3)
    rgb = np.zeros((H, W, 3), np.float32)
    rgb[obj] = (150, 175, 210)
    rgb += rng.normal(0, 9, rgb.shape)
    rgb = np.clip(rgb, 0, 255)
    # 0.5 mm band stretched outward above the wall and into the window (measured in the x pixel size)
    dist, (iy, ix) = ndi.distance_transform_edt(~obj, return_indices=True, sampling=(1 / PY, 1 / PX))
    band = (~obj) & (dist <= 0.5) & (y >= 9) & (x >= 4) & (x <= 69)
    rgb[band] = rgb[iy[band], ix[band]]
    alpha = (obj | band)
    # 1 mm frame bleed at left, right and bottom (edge colours stretched), then the transparent margin
    for c0, c1, src in ((int(3 * PX), int(4 * PX), int(4 * PX) + 1), (int(69 * PX), int(70 * PX), int(69 * PX) - 2)):
        sel = alpha[:, src]
        rgb[:, c0:c1] = rgb[:, src:src + 1]
        alpha[:, c0:c1] = sel[:, None]
    r0, r1 = int(46 * PY), int(47 * PY)
    rgb[r0:r1] = rgb[r0 - 1:r0]
    alpha[r0:r1] = alpha[r0 - 1:r0]
    Image.fromarray(np.dstack([rgb.astype(np.uint8), alpha.astype(np.uint8) * 255])).save(path)


JUDGEMENT2 = {
    "layer": "window_layer", "style": "structure",
    "frame": {"left": True, "right": True, "bottom": True, "top": False},
    "outer": [[3.0, 47.0, "F"], [3.0, 10.0, "L"],
              # each spire side in two pieces (as at a decoration); the upper pieces lie where the spire is
              # narrower than the search band, so the other side's edge falls into it
              [33.0, 10.0, "L", {"edge": "alpha"}], [33.643, 5.5, "L", {"edge": "alpha"}], [34.0, 3.0, "L", {"edge": "alpha"}],
              [34.357, 5.5, "L", {"edge": "alpha"}], [35.0, 10.0, "L"], [70.0, 10.0, "F"], [70.0, 47.0, "F"]],
    "holes": [{"name": "window", "cut": True, "path": [[15.0, 40.0, "L"], [15.0, 18.0, "L"], [58.0, 18.0, "L"], [58.0, 40.0, "L"]]}],
    "ignored": [], "objects": [{"name": "시험용 뾰족탑", "group": "spire", "box": [32.6, 2.4, 35.4, 10.0]}], "accept_thin": [],
}


def run(script, *args):
    r = subprocess.run([sys.executable, str(HERE / script), *map(str, args)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit(f"{script} failed")
    return r.stdout


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    png = out / "test_layer.png"
    draw(png)
    run("ct_extract.py", png, "--out", out / "result")
    work = out / "result" / "work" / "test_layer"
    run("ct_survey.py", work, "--no-tiles")
    (work / "judgement.json").write_text(json.dumps(JUDGEMENT, ensure_ascii=False, indent=1), encoding="utf-8")
    run("ct_fit.py", work, "--no-tiles")
    run("ct_plates.py", work)
    run("ct_export.py", work)
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}  {info}")

    meta = json.loads((work / "meta.json").read_text(encoding="utf-8"))
    check("frame bleed found and frame sides left/right/bottom", meta["has_frame_bleed"] and meta["frame_sides"]["left"]
          and meta["frame_sides"]["right"] and meta["frame_sides"]["bottom"], str(meta["frame_sides"]))
    O = json.loads((work / "outline.json").read_text(encoding="utf-8"))
    nodes = np.array([s["p"][0] for s in O["outer"]])
    errs = [float(np.min(np.hypot(*(nodes - np.array(c)).T))) for c in TRUE_CORNERS]
    check("outline corners on the drawn edges, not on the 0.5 mm band", max(errs) < 0.1, f"max corner error {max(errs):.3f} mm")
    P = json.loads((work / "plates.json").read_text(encoding="utf-8"))
    check("plate A width is the product width", abs(P["summary"]["A_width_mm"] - 65.0) < 0.01, f"{P['summary']['A_width_mm']} mm")
    kept = [r["name"] for r in P["list"]["B_kept_objects"]]
    check("spire kept whole in plate B", kept == ["첨탑"] and P["summary"]["B_lost"] == 0, str(kept))
    check("spire vanishes in plate A", P["summary"]["vanished_in_A"] >= 1, f"{P['summary']['vanished_in_A']} place(s)")
    sys.path.insert(0, str(HERE))
    import ct_export
    ai = out / "result" / "test_layer_cutline.ai"
    v = ct_export.verify_ai(ai)
    names = ["test_layer", "test_layer_line", "test_layer_cut_A", "test_layer_cut_A_thin", "test_layer_cut_B"]
    check("AI file: five PDF layers", v["ocgs"] == names, str(v["ocgs"]))
    check("AI file: curves in the PDF part", all(v["drawings_per_layer"].get(n, {}).get("c", 0) > 0 for n in names[1:]))
    check("AI file: five Illustrator layers with curves and the picture", [L["name"] for L in v["illustrator_layers"]] == names
          and v["illustrator_layers"][0]["raster"] and all(L["curves"] > 0 for L in v["illustrator_layers"][1:]))
    # ---- test 2
    png2 = out / "window_layer.png"
    draw2(png2)
    o2 = run("ct_extract.py", png2, "--width-mm", C2W, "--height-mm", C2H, "--out", out / "result2")
    work2 = out / "result2" / "work" / "window_layer"
    meta2 = json.loads((work2 / "meta.json").read_text(encoding="utf-8"))
    fl = meta2["frame_lines"]
    check("canvas with transparent margin, pixels not square: frame found",
          fl["left"] is not None and abs(fl["left"] - 3.0) < 0.07 and fl["right"] is not None and abs(fl["right"] - 70.0) < 0.07
          and fl["bottom"] is not None and abs(fl["bottom"] - 47.0) < 0.07 and abs(meta2["art_mm"][1] - C2H) < 0.05,
          f"frame lines {fl}, canvas {meta2['art_mm']} mm")
    run("ct_survey.py", work2, "--no-tiles")
    d2 = json.loads((work2 / "draft.json").read_text(encoding="utf-8"))
    check("outline found although one inside point falls into the window", len(d2["outer"]) >= 4 and len(d2["holes"]) >= 1,
          f"{len(d2['outer'])} outline vertices, {len(d2['holes'])} hole candidate(s)")
    (work2 / "judgement.json").write_text(json.dumps(JUDGEMENT2, ensure_ascii=False, indent=1), encoding="utf-8")
    run("ct_fit.py", work2, "--no-tiles")
    run("ct_plates.py", work2)
    O2 = json.loads((work2 / "outline.json").read_text(encoding="utf-8"))
    top = [s_["p"][0][1] for s_ in O2["outer"] if s_["t"] == "l" and abs(s_["p"][0][1] - s_["p"][1][1]) < 1e-6 and s_["p"][0][1] < 20]
    hn = np.array([s_["p"][0] for s_ in O2["holes"][0]["path"]])
    herr = max(float(np.min(np.hypot(*(hn - np.array(c)).T))) for c in [(15, 40), (15, 18), (58, 18), (58, 40)])
    check("top edge and window corners on the drawn edges", top and abs(top[0] - 10.0) < 0.08 and herr < 0.1,
          f"top at {top[0] if top else None}, max window corner error {herr:.3f} mm")
    pts2 = np.array([s_["p"][0] for s_ in O2["outer"]])
    tip = pts2[np.argmin(pts2[:, 1])]
    check("sharp spire: tip where it is drawn (the other side of the narrow tip not taken)",
          abs(tip[1] - SPIRE_TIP[1]) < 0.12 and abs(tip[0] - SPIRE_TIP[0]) < 0.08, f"tip at {np.round(tip, 3).tolist()}, drawn {list(SPIRE_TIP)}")
    P2 = json.loads((work2 / "plates.json").read_text(encoding="utf-8"))
    check("test 2 plate A width", abs(P2["summary"]["A_width_mm"] - 65.0) < 0.02, f"{P2['summary']['A_width_mm']} mm")
    check("spire kept in plate B and joined to the main body (no cut-off piece)",
          [r["name"] for r in P2["list"]["B_kept_objects"]] == ["시험용 뾰족탑"] and not P2["list"]["B_islands"] and P2["summary"]["B_pieces"] == 1,
          f"kept {[r['name'] for r in P2['list']['B_kept_objects']]}, B pieces {P2['summary']['B_pieces']}, B islands {len(P2['list']['B_islands'])}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED", "-", out / "result", out / "result2")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
