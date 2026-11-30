"""Read exact coordinates off the edge evidence, so vertices are not guessed from pictures.

Usage:
  python ct_probe.py WORK_DIR near X Y [R]           evidence points within R mm (default 0.6) of (X, Y), and the picture edge
  python ct_probe.py WORK_DIR h Y X0 X1               where a horizontal line at Y crosses the evidence / picture edge
  python ct_probe.py WORK_DIR v X Y0 Y1               where a vertical line at X crosses the evidence / picture edge
  python ct_probe.py WORK_DIR band X0 Y0 X1 Y1         x and y spread (10/50/90 %) of the evidence inside a box
                                                            (a straight edge shows as a tight spread in one axis)
  python ct_probe.py WORK_DIR line X0 Y0 X1 Y1           the same table along any segment you choose (for example straight
                                                            across a ledge or a shaded face), with the biggest colour steps
  python ct_probe.py WORK_DIR profile X Y [LEN]          from the picture edge nearest to (X, Y), walk inward along the
                                                            normal (LEN mm, default 2) and print, every pixel: depth, the
                                                            point, colour, how much the colour changed, fine texture, and
                                                            whether it is a copied band pixel. The biggest colour steps and
                                                            where copying stops and texture starts are listed at the end.
  python ct_probe.py WORK_DIR runs X0 Y0 X1 Y1 [TAU]     walk the segment and sum it up as runs: "same" (each pixel differs
                                                            from the one before by at most TAU, default 4, for 0.15 mm or
                                                            more: stretched colour fills like this), "changing" (real picture with texture or
                                                            edges) and "transparent". Use it to find a narrow gap that the band
                                                            has filled (between a tower and a spire): across the gap the row
                                                            shows a "same" run between two "changing" runs.
  python ct_probe.py WORK_DIR row Y X0 X1 [TAU]          the same along a horizontal line
  python ct_probe.py WORK_DIR col X Y0 Y1 [TAU]          the same along a vertical line
"line" and "profile" also print this run summary under their table.
All in art mm. "evidence" = picture edge moved inward by the band depth (the automatic real-edge guess).
"""
import sys
sys.dont_write_bytecode = True

sys.path.insert(0, __import__("os").path.dirname(__file__))
from ct_common import Work, read_json  # noqa: E402

import numpy as np
from shapely.geometry import LineString


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        return
    w = Work(sys.argv[1])
    mode = sys.argv[2]
    a = [float(v) for v in sys.argv[3:]]
    ev = read_json(w.p("evidence.json"))
    sets = {"evidence": [np.asarray(c["pts"]) for c in ev["evidence"]], "picture edge": [np.asarray(c["pts"]) for c in ev["alpha"]]}
    if mode == "near":
        x, y = a[0], a[1]
        r = a[2] if len(a) > 2 else 0.6
        for name, cs in sets.items():
            P = np.vstack(cs)
            d = np.hypot(P[:, 0] - x, P[:, 1] - y)
            m = d < r
            if not m.any():
                print(f"{name}: nothing within {r} mm")
                continue
            i = int(np.argmin(d))
            Q = P[m]
            print(f"{name}: nearest {np.round(P[i], 3).tolist()} at {d[i]:.3f} mm; within {r} mm x {Q[:, 0].min():.2f}..{Q[:, 0].max():.2f}, y {Q[:, 1].min():.2f}..{Q[:, 1].max():.2f}")
    elif mode in ("h", "v"):
        if mode == "h":
            y, x0, x1 = a
            L = LineString([(x0, y), (x1, y)])
        else:
            x, y0, y1 = a
            L = LineString([(x, y0), (x, y1)])
        for name, cs in sets.items():
            hits = []
            for c in cs:
                g = LineString(np.vstack([c, c[:1]])).intersection(L)
                for p in getattr(g, "geoms", [g]):
                    if not p.is_empty and p.geom_type == "Point":
                        hits.append(round(p.x if mode == "h" else p.y, 3))
            print(f"{name}: crossings at {'x' if mode == 'h' else 'y'} = {sorted(hits)}")
    elif mode == "band":
        x0, y0, x1, y1 = a
        for name, cs in sets.items():
            P = np.vstack(cs)
            m = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
            if not m.any():
                print(f"{name}: none in box")
                continue
            Q = P[m]
            print(f"{name}: {m.sum()} points; x 10/50/90% {np.round(np.percentile(Q[:, 0], [10, 50, 90]), 3).tolist()}, "
                  f"y 10/50/90% {np.round(np.percentile(Q[:, 1], [10, 50, 90]), 3).tolist()}")
    elif mode == "profile":
        profile(w, ev, a[0], a[1], a[2] if len(a) > 2 else 2.0)
    elif mode == "line":
        P0, P1 = np.array(a[:2]), np.array(a[2:4])
        L = float(np.linalg.norm(P1 - P0))
        table(w, P0, (P1 - P0) / max(L, 1e-9), L)
        print_runs(w, P0, (P1 - P0) / max(L, 1e-9), L)
    elif mode in ("runs", "row", "col"):
        if mode == "runs":
            P0, P1 = np.array(a[:2]), np.array(a[2:4])
            tau = a[4] if len(a) > 4 else 4.0
        elif mode == "row":
            P0, P1 = np.array([a[1], a[0]]), np.array([a[2], a[0]])
            tau = a[3] if len(a) > 3 else 4.0
        else:
            P0, P1 = np.array([a[0], a[1]]), np.array([a[0], a[2]])
            tau = a[3] if len(a) > 3 else 4.0
        L = float(np.linalg.norm(P1 - P0))
        print(f"from {np.round(P0, 3).tolist()} to {np.round(P1, 3).tolist()} ({L:.2f} mm)")
        print_runs(w, P0, (P1 - P0) / max(L, 1e-9), L, tau)
    else:
        print(__doc__)


def profile(w, ev, x, y, length):
    from PIL import Image
    from scipy import ndimage as ndi
    ppm = w.ppm
    best = None
    for c in ev["alpha"]:
        P = np.asarray(c["pts"])
        d = np.hypot(P[:, 0] - x, P[:, 1] - y)
        i = int(np.argmin(d))
        if best is None or d[i] < best[0]:
            best = (d[i], P, i)
    _, P, i = best
    k = 4
    t = P[(i + k) % len(P)] - P[(i - k) % len(P)]
    t = t / (np.linalg.norm(t) + 1e-12)
    n = np.array([-t[1], t[0]])
    rgba = w.art_rgba().astype(np.float32)
    a = rgba[..., 3] / 255.0
    probe = P[i] + n * 0.3
    if ndi.map_coordinates(a, [[probe[1] * ppm - 0.5], [probe[0] * ppm - 0.5]], order=1)[0] < 0.5:
        n = -n
    print(f"picture edge at {np.round(P[i], 3).tolist()}, inward direction {np.round(n, 3).tolist()}")
    table(w, P[i], n, length)
    print_runs(w, P[i], n, length)


def walk(w, start, n, length):
    """Pixel colours (nearest pixel, no smoothing) every pixel along a walk."""
    ppm = w.ppm
    rgba = w.art_rgba()
    H, W = rgba.shape[:2]
    out = []
    for dpt in np.arange(0.0, length + 1e-9, 1.0 / ppm):
        q = start + n * dpt
        r, c_ = int(np.floor(q[1] * ppm)), int(np.floor(q[0] * ppm))
        col = rgba[min(max(r, 0), H - 1), min(max(c_, 0), W - 1)].astype(float)
        out.append((float(dpt), q, col))
    return out


def runs_of(samples, ppm, tau=4.0, min_same_mm=0.15):
    """Split a walk into runs: transparent / same (each pixel differs from the previous one by at most
    tau in every channel, for at least min_same_mm: stretched colour) / changing (real picture)."""
    n = len(samples)
    cols = np.array([s_[2][:3] for s_ in samples])
    alpha = np.array([s_[2][3] for s_ in samples])
    step = np.zeros(n)
    step[1:] = np.abs(np.diff(cols, axis=0)).max(axis=1)
    step[1:][alpha[:-1] < 128] = 0.0                 # the first opaque pixel after a transparent one starts fresh
    kind = np.where(alpha < 128, 0, np.where(step <= tau, 1, 2))
    kind[0] = 0 if alpha[0] < 128 else 1
    # first pass: maximal runs of equal kind
    runs = []
    i = 0
    while i < n:
        j = i
        while j < n and kind[j] == kind[i]:
            j += 1
        runs.append([int(kind[i]), i, j])
        i = j
    # a "same" run must be long enough, otherwise it is part of the changing picture
    need = max(2, int(round(min_same_mm * ppm)))
    for r_ in runs:
        if r_[0] == 1 and r_[2] - r_[1] < need:
            r_[0] = 2
    merged = []
    for r_ in runs:
        if merged and merged[-1][0] == r_[0]:
            merged[-1][2] = r_[2]
        else:
            merged.append(list(r_))
    names = {0: "transparent", 1: "same", 2: "changing"}
    return [(names[k], i, j) for k, i, j in merged]


def print_runs(w, start, n, length, tau=4.0):
    ppm = w.ppm
    smp = walk(w, start, n, length)
    if not smp:
        return
    ks = runs_of(smp, ppm, tau)
    print(f"runs along the walk (same = each pixel within {tau:g} of the one before, for 0.15 mm or more = stretched colour):")
    for kind, i, j in ks:
        d0, d1 = smp[i][0], smp[j - 1][0] + 1.0 / ppm
        q0, q1 = smp[i][1], smp[j - 1][1]
        c = np.mean([s_[2][:3] for s_ in smp[i:j]], axis=0)
        print(f"  {kind:11s} {d0:6.2f} .. {d1:6.2f} mm along ({d1 - d0:5.2f} mm)  from ({q0[0]:.2f}, {q0[1]:.2f}) to ({q1[0]:.2f}, {q1[1]:.2f})"
              + (f"  colour {c[0]:.0f} {c[1]:.0f} {c[2]:.0f}" if kind != "transparent" else ""))


def table(w, start, n, length):
    from PIL import Image
    from scipy import ndimage as ndi
    ppm = w.ppm
    rgba = w.art_rgba().astype(np.float32)
    band = np.asarray(Image.open(w.p("band_mask.png"))) > 0 if w.p("band_mask.png").exists() else None
    lum = rgba[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    tex = ndi.gaussian_filter(np.abs(lum - ndi.gaussian_filter(lum, 1.5)), max(1.0, 0.04 * ppm))
    steps = np.arange(0.0, length + 1e-9, 1.0 / ppm)
    rows = []
    prev = None
    for dpt in steps:
        q = start + n * dpt
        r, c_ = q[1] * ppm - 0.5, q[0] * ppm - 0.5
        col = [float(ndi.map_coordinates(rgba[..., ch], [[r], [c_]], order=1)[0]) for ch in range(4)]
        tx = float(ndi.map_coordinates(tex, [[r], [c_]], order=1)[0])
        cp = bool(band[int(round(r)), int(round(c_))]) if band is not None and 0 <= int(round(r)) < band.shape[0] and 0 <= int(round(c_)) < band.shape[1] else False
        ch = 0.0 if prev is None else float(np.max(np.abs(np.array(col[:3]) - np.array(prev))))
        prev = col[:3]
        rows.append((dpt, q, col, ch, tx, cp))
    print(" depth    x       y      R   G   B   A   change texture copied")
    for dpt, q, col, ch, tx, cp in rows:
        print(f" {dpt:5.3f} {q[0]:7.3f} {q[1]:7.3f}  {col[0]:3.0f} {col[1]:3.0f} {col[2]:3.0f} {col[3]:3.0f}  {ch:5.1f}  {tx:6.2f}   {'copy' if cp else ''}")
    ref = np.median([r_[4] for r_ in rows[len(rows) // 2:]])
    big = sorted(rows[1:], key=lambda r_: -r_[3])[:3]
    print("biggest colour steps at depth:", [f"{r_[0]:.2f} mm ({r_[3]:.0f})" for r_ in sorted(big, key=lambda r_: r_[0])])
    last_copy = max([r_[0] for r_ in rows if r_[5]], default=None)
    print("copied band ends at depth:", f"{last_copy:.2f} mm" if last_copy is not None else "none")
    onset = next((r_[0] for r_ in rows if r_[4] > 0.6 * ref and r_[0] > (last_copy or 0)), None)
    print("fine texture reaches 60% of its level further in at depth:", f"{onset:.2f} mm" if onset is not None else "not within the profile")
    return rows


if __name__ == "__main__":
    main()
