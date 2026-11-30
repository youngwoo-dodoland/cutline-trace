"""Optional step 5b: have Adobe Illustrator itself build the AI file (picture with its transparency).

Usage:
  python ct_illustrator.py WORK_DIR [--out-dir DIR] [--run]

The AI file from ct_export.py already opens in Illustrator with its layers apart. This step is for
when a file saved by Illustrator itself is wanted (the picture layer then keeps its transparency).

Always writes <out>/<layer>_illustrator/ with
  make_ai.jsx   Illustrator script (ExtendScript)
  data.js       the paths and styles (read by make_ai.jsx)
  art.png       the layer picture
When make_ai.jsx runs inside Illustrator it creates <out>/<layer>_cutline_illustrator.ai (layers
<layer>, <layer>_line, <layer>_cut_A, <layer>_cut_A_thin, <layer>_cut_B, every path rebuilt with its
Bezier points), closes it, opens it again, counts layers and points into
<layer>_illustrator/result.txt, and closes it. It closes only the documents it opened.

Three ways to run make_ai.jsx:
  1. Windows, automatically:  --run  (PowerShell drives Illustrator through COM)
     Also works from WSL when powershell.exe is reachable.
  2. macOS, automatically:    --run  (osascript tells Illustrator to "do javascript" the file)
  3. By hand, anywhere:       in Illustrator choose File > Scripts > Other Script... and pick
                              <out>/<layer>_illustrator/make_ai.jsx
Without --run, or when the automatic run fails, the script prints the by-hand instructions.
Uses only the Python standard library.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent
PT = 72.0 / 25.4

JSX = r"""#target illustrator
// Built by cutline-trace (ct_illustrator.py). Reads data.js next to this file.
(function () {
  var root = File($.fileName).parent;
  function readText(f) { f.encoding = 'UTF-8'; f.open('r'); var t = f.read(); f.close(); return t; }
  var D = eval('(' + readText(new File(root + '/data.js')) + ')');
  var auto = new File(root + '/auto.txt').exists;
  var res = new File(root + '/result.txt'); res.encoding = 'UTF-8'; res.open('w');
  var doc = null, lines = [];
  function log(s) { lines.push(s); res.writeln(s); }
  try {
    if (auto) app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;
    doc = app.documents.add(DocumentColorSpace.RGB, D.w, D.h);
    var made = [];
    for (var i = 0; i < D.layers.length; i++) {
      var spec = D.layers[i];
      var L = (i === 0) ? doc.layers[0] : doc.layers.add();
      L.name = spec.name;
      made.push(L);
      if (spec.image) {
        var pl = L.placedItems.add();
        pl.file = new File(root + '/' + spec.image);
        pl.width = spec.img_w; pl.height = spec.img_h;
        pl.position = [spec.img_x, D.h - spec.img_y];
        pl.embed();
        continue;
      }
      var col = new RGBColor(); col.red = spec.rgb[0]; col.green = spec.rgb[1]; col.blue = spec.rgb[2];
      for (var r = 0; r < spec.rings.length; r++) {
        var ring = spec.rings[r];
        var p = L.pathItems.add();
        for (var k = 0; k < ring.length; k++) {
          var n = ring[k];
          var q = p.pathPoints.add();
          q.anchor = [n[0], D.h - n[1]];
          q.leftDirection = [n[2], D.h - n[3]];
          q.rightDirection = [n[4], D.h - n[5]];
          q.pointType = n[6] ? PointType.SMOOTH : PointType.CORNER;
        }
        p.closed = true; p.filled = false; p.stroked = true;
        p.strokeColor = col; p.strokeWidth = spec.width;
        if (spec.dash && spec.dash.length) p.strokeDashes = spec.dash;
      }
    }
    for (var j = 0; j < made.length; j++) made[j].zOrder(ZOrderMethod.BRINGTOFRONT);   // picture at the bottom
    var opts = new IllustratorSaveOptions();
    opts.pdfCompatible = true; opts.compressed = true; opts.embedLinkedFiles = true;
    var out = new File(root.parent + '/' + D.out_name);
    doc.saveAs(out, opts);
    doc.close(SaveOptions.DONOTSAVECHANGES); doc = null;
    doc = app.open(out);
    log('file\t' + out.fsName);
    log('app ' + app.version + ' layers ' + doc.layers.length);
    for (var m = 0; m < doc.layers.length; m++) {
      var LL = doc.layers[m], curved = 0, pts = 0;
      for (var a = 0; a < LL.pathItems.length; a++) {
        var pp = LL.pathItems[a].pathPoints;
        for (var b = 0; b < pp.length; b++) {
          pts++;
          var an = pp[b].anchor, ld = pp[b].leftDirection, rd = pp[b].rightDirection;
          if (Math.abs(an[0] - ld[0]) + Math.abs(an[1] - ld[1]) + Math.abs(an[0] - rd[0]) + Math.abs(an[1] - rd[1]) > 1e-3) curved++;
        }
      }
      log('layer\t' + LL.name + '\t' + LL.pathItems.length + '\t' + pts + '\t' + curved + '\t' + LL.rasterItems.length + '\t' + LL.placedItems.length);
    }
    doc.close(SaveOptions.DONOTSAVECHANGES); doc = null;
    log('done');
  } catch (e) {
    log('ERROR ' + e + ' line ' + e.line);
    if (doc) { try { doc.close(SaveOptions.DONOTSAVECHANGES); } catch (_) {} }
  }
  res.close();
  if (!auto) alert('cutline-trace\n' + lines.join('\n'));
})();
"""


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def placement(meta, cfg):
    """Same as ct_common.placement (kept here so this script needs only the standard library):
    AI/PDF input -> the original page with the picture where it sat; PNG input -> picture + margin."""
    W, H = meta["art_mm"]
    if meta.get("page_bbox_mm") and meta.get("page_pt"):
        bx0, by0, bx1, by1 = meta["page_bbox_mm"]
        sx, sy = (bx1 - bx0) / W, (by1 - by0) / H
        pw, ph = meta["page_pt"]
        return pw, ph, (lambda x, y: ((bx0 + sx * x) * PT, (by0 + sy * y) * PT))
    m = cfg["style"]["page_margin_mm"]
    return (W + 2 * m) * PT, (H + 2 * m) * PT, (lambda x, y: ((x + m) * PT, (y + m) * PT))


def nodes_of(ring, place):
    import math
    out = []
    for i, s in enumerate(ring):
        prev = ring[i - 1]
        a = s["p"][0]
        rd = s["p"][1] if s["t"] == "c" else a
        ld = prev["p"][2] if prev["t"] == "c" else a
        smooth = False
        if prev["t"] == "c" and s["t"] == "c":
            u = (a[0] - ld[0], a[1] - ld[1])
            v = (rd[0] - a[0], rd[1] - a[1])
            nu, nv = math.hypot(*u), math.hypot(*v)
            smooth = nu > 1e-9 and nv > 1e-9 and (u[0] * v[0] + u[1] * v[1]) / (nu * nv) > 0.999
        f = lambda p: [round(v, 4) for v in place(p[0], p[1])]
        out.append(f(a) + f(ld) + f(rd) + [1 if smooth else 0])
    return out


def build(work, out_dir):
    work = Path(work)
    meta = read_json(work / "meta.json")
    O = read_json(work / "outline.json")
    P = read_json(work / "plates.json")
    cfg = read_json(HERE.parent / "config.json")
    layer = meta["layer"]
    st = cfg["style"]
    Wmm, Hmm = meta["art_mm"]
    pw, ph, place = placement(meta, cfg)
    x0, y0 = place(0.0, 0.0)
    x1, y1 = place(Wmm, Hmm)
    out = Path(out_dir or meta["out_dir"])
    stage = out / f"{layer}_illustrator"
    stage.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(work / "art.png", stage / "art.png")

    def rings_of(key):
        rs = [O["outer"]] + [h["path"] for h in O["holes"]] if key == "line" else [r for pc in P[key] for r in [pc["outer"]] + pc["holes"]]
        return [nodes_of(r, place) for r in rs if r]

    def sty(name):
        s = st[name]
        return {"rgb": [round(v * 255) for v in s["rgb"]], "width": s["width_pt"], "dash": s.get("dash", [])}

    data = {"w": round(pw, 4), "h": round(ph, 4), "out_name": f"{layer}_cutline_illustrator.ai",
            "layers": [{"name": layer, "image": "art.png", "img_x": round(x0, 4), "img_y": round(y0, 4),
                        "img_w": round(x1 - x0, 4), "img_h": round(y1 - y0, 4)},
                       {"name": f"{layer}_line", **sty("line"), "rings": rings_of("line")},
                       {"name": f"{layer}_cut_A", **sty("cut_A"), "rings": rings_of("A")},
                       {"name": f"{layer}_cut_A_thin", **sty("cut_A_thin"), "rings": rings_of("A_thin")},
                       {"name": f"{layer}_cut_B", **sty("cut_B"), "rings": rings_of("B")}]}
    (stage / "data.js").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (stage / "make_ai.jsx").write_text(JSX, encoding="utf-8")
    for f in ("result.txt", "auto.txt"):
        if (stage / f).exists():
            (stage / f).unlink()
    return stage, out / data["out_name"]


def _is_wsl():
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def _win_path(p):
    if os.name == "nt":
        return str(Path(p).resolve())
    r = subprocess.run(["wslpath", "-w", str(Path(p).resolve())], capture_output=True, text=True)
    return r.stdout.strip()


def run_windows(jsx, timeout):
    ps = os.environ.get("CT_POWERSHELL") or shutil.which("powershell") or shutil.which("powershell.exe")
    if ps is None:
        return False, "PowerShell not found (set CT_POWERSHELL to powershell.exe)"
    script = ("$was = @(Get-Process -Name Illustrator -ErrorAction SilentlyContinue).Count; "
              "$ai = New-Object -ComObject Illustrator.Application; "
              f"$ai.DoJavaScriptFile('{_win_path(jsx)}'); "
              "if ($was -eq 0 -and $ai.Documents.Count -eq 0) { $ai.Quit() }")
    r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return r.returncode == 0, (r.stdout + r.stderr).strip()[-600:]


def run_macos(jsx, timeout):
    osa = shutil.which("osascript")
    if osa is None:
        return False, "osascript not found"
    script = f'tell application id "com.adobe.illustrator" to do javascript (POSIX file "{Path(jsx).resolve()}" as alias)'
    r = subprocess.run([osa, "-e", script], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return r.returncode == 0, (r.stdout + r.stderr).strip()[-600:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--out-dir")
    ap.add_argument("--run", action="store_true", help="drive Illustrator automatically (Windows / WSL / macOS)")
    ap.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args()
    stage, target = build(a.work, a.out_dir)
    jsx = stage / "make_ai.jsx"
    print(f"Illustrator script ready: {jsx}")
    by_hand = (f"By hand: open Adobe Illustrator, choose File > Scripts > Other Script..., pick\n  {jsx}\n"
               f"It writes {target} and shows what it found when done.")
    if not a.run:
        print(by_hand)
        return 0
    (stage / "auto.txt").write_text("run by ct_illustrator.py\n", encoding="utf-8")
    if sys.platform == "darwin":
        ok, msg = run_macos(jsx, a.timeout)
    elif os.name == "nt" or _is_wsl():
        ok, msg = run_windows(jsx, a.timeout)
    else:
        ok, msg = False, "no Illustrator on this system (Windows or macOS needed)"
    (stage / "auto.txt").unlink(missing_ok=True)
    res = (stage / "result.txt").read_text(encoding="utf-8-sig") if (stage / "result.txt").exists() else ""
    if res:
        print(res.strip())
    if "done" in res and target.exists():
        print(f"Illustrator file: {target}")
        return 0
    print(f"automatic run did not finish ({msg})")
    print(by_hand)
    return 1


if __name__ == "__main__":
    sys.exit(main())
