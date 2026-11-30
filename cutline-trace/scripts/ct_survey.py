"""Step 1a. Find the stretched-colour bleed band, propose where the real outline is, and draw survey views.

Usage:
  python ct_survey.py WORK_DIR [--config FILE] [--no-tiles]

Reads WORK_DIR/art.png and meta.json (from ct_extract.py). Writes into WORK_DIR:
  bleed.png          band found automatically (colour stretched outward from the edge), tinted on the art
  evidence.json      alpha edge contours with the measured band depth, and the "evidence" contours:
                     the picture edge moved inward by the (smoothed) band depth = the automatic guess
                     of the real outline (rule 1, 2)
  texture.png        what kind of picture each pixel is: green = fine texture (real surface), grey = flat
                     (no change; flat bands and softly shaded faces both look like this), magenta =
                     streaks along the outward direction (colour stretched outward: rays, smears)
  evidence.json      also "evidence_texture": the picture edge moved inward to where fine texture begins
                     (a second guess for flat or blurred bands that are not exact copies; "edge": "texture")
  draft.json         a first judgement file built from the evidence (vertex list, line/curve pieces,
                     frame sides, hole candidates). The model edits a copy of it into judgement.json.
  survey/overview.png, survey/tiles/*.png and survey/tiles.json   views for the model to look at

How the band is found: a bleed band is made by stretching the edge colour outward, so along the
outward direction its colour stays the same. A pixel is "stretched" when its colour equals the colour
of the next K pixels outward (within tau levels) for some direction within 45 degrees of the outward
normal. The band grows from the picture edge inward along the normal only, never sideways, so smooth
areas of the object are not swallowed unless they touch the edge.
"""
import sys
sys.dont_write_bytecode = True

sys.path.insert(0, __import__("os").path.dirname(__file__))
from ct_common import View, Work, load_config, read_json, resample, tiles_along, write_json  # noqa: E402

import argparse
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.signal import medfilt
from skimage import measure


def inward_normals(inside, ppm):
    dist, (iy, ix) = ndi.distance_transform_edt(inside, return_indices=True)
    H, W = inside.shape
    yy, xx = np.mgrid[0:H, 0:W]
    ny, nx = (yy - iy).astype(np.float32), (xx - ix).astype(np.float32)
    # outside pixels: point away from the nearest inside pixel, flipped (still "inward")
    dout, (oy, ox) = ndi.distance_transform_edt(~inside, return_indices=True)
    out = ~inside
    ny[out] = (oy - yy)[out]
    nx[out] = (ox - xx)[out]
    nn = np.hypot(nx, ny) + 1e-6
    nx, ny = nx / nn, ny / nn
    sig = max(1.0, 0.1 * ppm)
    nx = ndi.gaussian_filter(nx, sig)
    ny = ndi.gaussian_filter(ny, sig)
    nn = np.hypot(nx, ny) + 1e-6
    return dist, nx / nn, ny / nn


def find_band(rgba, ppm, cfg):
    bd = cfg["bleed_detect"]
    a = rgba[..., 3].astype(np.float32) / 255.0
    inside = a > 0.5
    rgb = rgba[..., :3].astype(np.float32).copy()
    _, (oy, ox) = ndi.distance_transform_edt(~inside, return_indices=True)
    rgb[~inside] = rgb[oy[~inside], ox[~inside]]
    dist, nx, ny = inward_normals(inside, ppm)
    maxd = bd["max_depth_mm"] * ppm
    near = inside & (dist < maxd)
    py, px = np.nonzero(near)
    fy, fx = py.astype(np.float32), px.astype(np.float32)
    vnx, vny = nx[near], ny[near]
    K = max(3, int(round(bd["run_mm"] * ppm)))
    tau = bd["tau"]
    own = rgb[py, px]
    best = np.full(len(py), 1e9, np.float32)
    for dth in np.radians([-45, -30, -15, 0, 15, 30, 45]):
        c, s = math.cos(dth), math.sin(dth)
        ux, uy = vnx * c - vny * s, vnx * s + vny * c
        worst = np.zeros(len(py), np.float32)
        for k in range(1, K + 1):
            for ch in range(3):
                v = ndi.map_coordinates(rgb[..., ch], [fy - k * uy, fx - k * ux], order=1, mode="nearest")
                np.maximum(worst, np.abs(v - own[:, ch]), out=worst)
        np.minimum(best, worst, out=best)
    R = np.zeros(inside.shape, bool)
    R[py, px] = best <= tau
    B = R & (dist <= 1.5)
    H, W = inside.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for _ in range(int(maxd) + 2):
        prev = ndi.map_coordinates(B.astype(np.float32), [yy - ny, xx - nx], order=1, mode="constant", cval=1.0) > 0.25
        Bn = B | (R & prev)
        if Bn.sum() == B.sum():
            break
        B = Bn
    return inside, B, dist, nx, ny


def alpha_contours(a, ppm, min_len_px=12):
    pad = np.pad(a, 1)
    out = []
    for c in measure.find_contours(pad, 0.5):
        c = c - 1.0
        if len(c) < min_len_px:
            continue
        out.append(c[:, ::-1].copy())   # (x, y) in px
    return out


def depth_along(contour_px, B, inside, ppm, cfg):
    """Band depth (px) at each point of an alpha contour, measured inward along the normal."""
    bd = cfg["bleed_detect"]
    c = resample(contour_px, 0.5, closed=True)
    sm = ndi.gaussian_filter(inside.astype(np.float32), 1.0)
    gy, gx = np.gradient(sm)
    nx = ndi.map_coordinates(gx, [c[:, 1], c[:, 0]], order=1)
    ny = ndi.map_coordinates(gy, [c[:, 1], c[:, 0]], order=1)
    nn = np.hypot(nx, ny) + 1e-9
    nx, ny = nx / nn, ny / nn
    maxd = bd["max_depth_mm"] * ppm
    steps = np.arange(0.0, maxd + 0.5, 0.5)
    X = c[:, 0][:, None] + steps[None, :] * nx[:, None]
    Y = c[:, 1][:, None] + steps[None, :] * ny[:, None]
    S = ndi.map_coordinates(B.astype(np.float32), [Y.ravel(), X.ravel()], order=0, mode="constant").reshape(X.shape) > 0.5
    depth = np.zeros(len(c))
    for i in range(len(c)):
        row = S[i]
        if not row[2:4].any():
            continue
        j = 2
        while j < len(row) - 1 and (row[j] or row[j + 1]):
            j += 1
        depth[i] = max(0.0, steps[j] - bd["depth_bias_px"])
    raw = depth.copy()
    win = int(round(bd["depth_median_mm"] * ppm / 0.5)) | 1
    if win >= 3 and len(depth) > win:
        ext = np.concatenate([depth[-win:], depth, depth[:win]])
        depth = medfilt(ext, win)[win:-win]
        sg = bd["depth_smooth_mm"] * ppm / 0.5
        ext = np.concatenate([depth[-win:], depth, depth[:win]])
        depth = ndi.gaussian_filter1d(ext, sg)[win:-win]
    return c, np.column_stack([nx, ny]), raw, depth


def texture_maps(rgba, inside, nx, ny, dist, ppm, cfg):
    """What kind of picture each pixel is, for the eye and for the texture-onset guess:
      tex     fine texture (high-pass luminance, local mean)        - real painted surface, water waves, hair
      flat    almost no colour change at all                       - flat or softly shaded areas, flat bands
      streak  colour changes only across the outward direction      - colour stretched outward (rays, streaks)
    """
    tc = cfg["texture"]
    rgb = rgba[..., :3].astype(np.float32).copy()
    _, (oy, ox) = ndi.distance_transform_edt(~inside, return_indices=True)
    rgb[~inside] = rgb[oy[~inside], ox[~inside]]
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    Jxx = Jxy = Jyy = 0.0
    for ch in range(3):
        gx = ndi.gaussian_filter(rgb[..., ch], 0.8, order=(0, 1))
        gy = ndi.gaussian_filter(rgb[..., ch], 0.8, order=(1, 0))
        Jxx = Jxx + gx * gx
        Jxy = Jxy + gx * gy
        Jyy = Jyy + gy * gy
    st = max(1.0, tc["window_mm"] * ppm)
    Jxx, Jxy, Jyy = [ndi.gaussian_filter(v, st) for v in (Jxx, Jxy, Jyy)]
    tr = Jxx + Jyy
    disc = np.sqrt(np.maximum(0, (tr / 2) ** 2 - (Jxx * Jyy - Jxy ** 2)))
    coh = (2 * disc / (tr + 1e-6)) ** 2
    th = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
    along = np.abs(np.cos(th) * nx + np.sin(th) * ny)        # 0: gradient across the normal = streaks along it
    hp = np.abs(lum - ndi.gaussian_filter(lum, tc["highpass_px"]))
    tex = ndi.gaussian_filter(hp, st)
    flat = np.sqrt(tr) < tc["flat_grad"]
    streak = (coh > tc["streak_coherence"]) & (along < tc["streak_along"]) & ~flat & (dist < tc["near_edge_mm"] * ppm)
    return tex, flat, streak, lum


def texture_picture(rgba, inside, tex, flat, streak, lum):
    """Grey picture; green = fine texture, darker grey = flat, magenta = streaks along the outward direction."""
    g = (lum[..., None] / 255.0) * 0.55 + 0.45
    vis = g * np.array([255.0, 255.0, 255.0])
    t = np.clip(tex / (np.percentile(tex[inside], 90) + 1e-6), 0, 1)[..., None]
    vis = vis * (1 - 0.65 * t) + np.array([30.0, 160.0, 60.0]) * (0.65 * t)
    m = flat & inside
    vis[m] = vis[m] * 0.55 + np.array([140.0, 140.0, 140.0]) * 0.45
    vis[streak] = vis[streak] * 0.35 + np.array([230.0, 0.0, 200.0]) * 0.65
    out = np.dstack([np.clip(vis, 0, 255).astype(np.uint8), rgba[..., 3]])
    return out


def texture_depth_along(c, n, tex, inside, ppm, cfg):
    """Depth (px) from the picture edge, along the inward normal, where fine texture begins."""
    tc = cfg["texture"]
    dist = ndi.distance_transform_edt(inside)
    deep = inside & (dist > 1.5 * ppm)
    ref = np.median(tex[deep]) if deep.any() else np.median(tex[inside])
    thr = tc["onset_fraction"] * ref
    maxd = cfg["bleed_detect"]["max_depth_mm"] * ppm
    steps = np.arange(0.0, maxd + 0.5, 0.5)
    X = c[:, 0][:, None] + steps[None, :] * n[:, 0][:, None]
    Y = c[:, 1][:, None] + steps[None, :] * n[:, 1][:, None]
    T = ndi.map_coordinates(tex, [Y.ravel(), X.ravel()], order=1, mode="nearest").reshape(X.shape) > thr
    run = max(2, int(round(tc["onset_run_mm"] * ppm / 0.5)))
    depth = np.full(len(c), steps[-1])
    for i in range(len(c)):
        row = T[i]
        for j in range(1, len(row) - run):
            if row[j:j + run].all():
                depth[i] = steps[j]
                break
    win = int(round(cfg["bleed_detect"]["depth_median_mm"] * ppm / 0.5)) | 1
    if win >= 3 and len(depth) > win:
        ext = np.concatenate([depth[-win:], depth, depth[:win]])
        depth = medfilt(ext, win)[win:-win]
    return depth


def evidence_mask(inside, contours, ppm, shape):
    """inside minus the strips from each alpha contour point inward by its smoothed depth."""
    H, W = shape
    rem = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(rem)
    for c, n, _, dep in contours:
        for (x, y), (nx, ny), t in zip(c, n, dep):
            if t <= 0.5:
                continue
            d.line([(x, y), (x + nx * t, y + ny * t)], fill=255, width=3)
    rem = np.asarray(rem) > 0
    E = inside & ~rem
    E = ndi.binary_opening(E, iterations=1)
    return E


def encloses_object(c, g, mask, ppm, n=48):
    """Is the inside of this closed contour object (outer outline) or empty (a hole)? Decided by the
    pixels just inside the contour at many places along it, not by one point (one point can fall into
    a hole of the object)."""
    from shapely.geometry import Point
    from shapely.prepared import prep
    pg = prep(g)
    m = len(c)
    votes = []
    step = 0.9 / ppm
    for i in np.linspace(0, m - 1, min(n, m), dtype=int):
        t = c[(i + 2) % m] - c[(i - 2) % m]
        nt = np.hypot(*t)
        if nt < 1e-9:
            continue
        nrm = np.array([-t[1], t[0]]) / nt
        for sgn in (1, -1):
            q = c[i] + sgn * nrm * step
            if pg.contains(Point(q)):
                r, cc = int(q[1] * ppm), int(q[0] * ppm)
                if 0 <= r < mask.shape[0] and 0 <= cc < mask.shape[1]:
                    votes.append(bool(mask[r, cc]))
                break
    return bool(np.mean(votes) > 0.5) if votes else False


def contours_mm(mask, ppm, min_area_mm2):
    from shapely.geometry import Polygon
    sm = ndi.gaussian_filter(mask.astype(np.float32), 0.7)
    out = []
    for c in measure.find_contours(np.pad(sm, 1), 0.5):
        c = ((c - 1.0)[:, ::-1] + 0.5) / ppm            # pixel i covers [i, i+1) / ppm mm: its centre is (i + 0.5) / ppm
        if len(c) < 8:
            continue
        g = Polygon(c)
        if not g.is_valid:
            g = g.buffer(0)
        if g.area < min_area_mm2:
            continue
        out.append({"pts": np.round(c, 4).tolist(), "area": round(g.area, 3), "encloses_object": encloses_object(c, g, mask, ppm)})
    out.sort(key=lambda e: -e["area"])
    return out


# ----------------------------------------------------------------------------- draft judgement

def draft_ring(pts, frame, cfg):
    """Ring (mm) -> draft vertex list [[x, y, type], ...] (type of the piece to the next vertex).
    Points lying on a frame line (already snapped there by build_draft) make F pieces. When the result
    has more than draft.max_per_10mm vertices per 10 mm, it is simplified again more coarsely (the draft
    is a starting point, not the answer)."""
    from shapely.geometry import LineString
    dc = cfg["draft"]
    q = np.asarray(pts, float)
    per = float(LineString(np.vstack([q, q[:1]])).length)
    tol = dc["simplify_mm"]
    out = _draft_ring(q, frame, cfg, tol)
    while len(out) > dc["max_per_10mm"] * per / 10 and tol < dc["simplify_max_mm"]:
        tol = min(dc["simplify_max_mm"], tol * 1.5)
        out = _draft_ring(q, frame, cfg, tol)
    return out


def _draft_ring(q, frame, cfg, simplify_mm):
    from shapely.geometry import LineString
    dc = cfg["draft"]
    if np.allclose(q[0], q[-1]):
        q = q[:-1]

    def on_frame(v):
        tags = set()
        for side, k in (("left", 0), ("right", 0), ("bottom", 1), ("top", 1)):
            if frame.get(side) is not None and abs(v[k] - frame[side]) < 1e-3:
                tags.add(side)
        return tags

    ls = LineString(np.vstack([q, q[:1]]))
    simp = np.asarray(ls.simplify(simplify_mm, preserve_topology=False).coords)[:-1]
    idx = []
    j = 0
    for v in simp:
        dd = np.hypot(*(q - v).T)
        idx.append(int(np.argmin(dd)))
    n = len(simp)
    tags = [on_frame(v) for v in simp]
    types = []
    for k in range(n):
        a, b = idx[k], idx[(k + 1) % n]
        if tags[k] & tags[(k + 1) % n]:
            types.append("F")
            continue
        sub = q[a:b + 1] if b > a else np.vstack([q[a:], q[:b + 1]])
        A, Bp = simp[k], simp[(k + 1) % n]
        L = np.linalg.norm(Bp - A)
        if L < 1e-9 or len(sub) < 3:
            types.append("L")
            continue
        dvec = (Bp - A) / L
        dev = np.abs((sub[:, 0] - A[0]) * dvec[1] - (sub[:, 1] - A[1]) * dvec[0]).max()
        types.append("T" if dev > 0.035 else "L")
    verts = [[round(float(x), 3), round(float(y), 3), t] for (x, y), t in zip(simp, types)]
    # merge runs of curve pieces that turn gently into one T piece
    out = []
    for k in range(n):
        x, y, t = verts[k]
        prev = verts[k - 1]
        if prev[2] == "T" and t == "T" and out:
            pv = np.array(prev[:2]); pc = np.array([x, y]); pn = np.array(verts[(k + 1) % n][:2])
            u, w_ = pc - pv, pn - pc
            ang = math.degrees(math.acos(np.clip(u @ w_ / (np.linalg.norm(u) * np.linalg.norm(w_) + 1e-12), -1, 1)))
            if ang < dc["curve_turn_max_deg"]:
                continue
        out.append(verts[k])
    # drop vertices that leave a piece shorter than 0.25 mm (not frame corners)
    changed = True
    while changed and len(out) > 4:
        changed = False
        for k in range(len(out)):
            a, b = out[k], out[(k + 1) % len(out)]
            if a[2] != "F" and math.dist(a[:2], b[:2]) < 0.25 and not on_frame(b[:2]):
                del out[(k + 1) % len(out)]
                changed = True
                break
    return out


def frame_fill(P, frame, fs):
    """Extend the evidence polygon to the frame lines where it comes within fs of them, and cut it
    at the frame lines, so frame sides become straight and their corners square (rule 3)."""
    from shapely.geometry import box
    from shapely.ops import unary_union
    big = 1e4
    rects = []
    for side in ("left", "right", "bottom", "top"):
        v = frame.get(side)
        if v is None:
            continue
        zone = {"left": box(-big, -big, v + fs, big), "right": box(v - fs, -big, big, big),
                "bottom": box(-big, v - fs, big, big), "top": box(-big, -big, big, v + fs)}[side]
        for g in getattr(P.intersection(zone), "geoms", [P.intersection(zone)]):
            if g.is_empty or g.area < 1e-4:
                continue
            x0, y0, x1, y1 = g.bounds
            rects.append({"left": box(v, y0, x1, y1), "right": box(x0, y0, v, y1),
                          "bottom": box(x0, y0, x1, v), "top": box(x0, v, x1, y1)}[side])
    from shapely.geometry import Point
    for sx in ("left", "right"):
        for sy in ("bottom", "top"):
            if frame.get(sx) is None or frame.get(sy) is None:
                continue
            c = (frame[sx], frame[sy])
            if P.distance(Point(c)) < 2.5 * fs:            # a frame corner: make it square
                rects.append(box(c[0] - 3 * fs, c[1] - 3 * fs, c[0] + 3 * fs, c[1] + 3 * fs).intersection(P.buffer(3 * fs).envelope))
    P2 = unary_union([P] + rects)
    lim = box(frame.get("left") if frame.get("left") is not None else -big,
              frame.get("top") if frame.get("top") is not None else -big,
              frame.get("right") if frame.get("right") is not None else big,
              frame.get("bottom") if frame.get("bottom") is not None else big)
    P2 = P2.intersection(lim)
    if P2.geom_type != "Polygon":
        P2 = max(getattr(P2, "geoms", [P2]), key=lambda g: g.area)
    return P2


def inscribed_width(g):
    """Narrow side of a shape (rule 4): diameter of the largest circle that fits inside it."""
    lo, hi = 0.0, max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1])
    for _ in range(18):
        mid = (lo + hi) / 2
        if g.buffer(-mid / 2).is_empty:
            hi = mid
        else:
            lo = mid
    return lo


def build_draft(ev, meta, cfg, ppm):
    from shapely.geometry import Polygon
    cons = ev["evidence"]
    outer = next((c for c in cons if c["encloses_object"]), None)
    if outer is None:
        lines = [f"  contour {k}: area {c['area']} mm2, inside is {'object' if c['encloses_object'] else 'empty'}" for k, c in enumerate(cons[:8])]
        raise SystemExit("no object outline found: no closed edge contour has the object on its inside.\n"
                         + ("\n".join(lines) if lines else "  no contour at all: the picture may be empty or fully transparent") +
                         "\nCheck art.png in the work folder (is the layer picture there, with transparency?) and the size given to ct_extract.py.")
    frame = meta["frame_lines"]
    P = Polygon(outer["pts"]).buffer(0)
    Pf = frame_fill(P, frame, cfg["draft"]["frame_snap_mm"])
    holes = []
    for c in cons:
        if c is outer or c["encloses_object"]:
            continue
        g = Polygon(c["pts"]).buffer(0)
        if not P.contains(g.representative_point()):
            continue
        e = [inscribed_width(g)]
        holes.append({"name": f"hole{len(holes) + 1}", "narrow_side_mm": round(e[0], 2), "area_mm2": round(g.area, 2),
                      "cut": bool(e[0] >= cfg["holes"]["min_narrow_side_mm"]),
                      "path": draft_ring(c["pts"], {}, cfg)})
    others = [c for c in cons if c is not outer and c["encloses_object"] and c["area"] > cfg["draft"]["min_hole_area_mm2"]]
    return {
        "layer": meta["layer"],
        "units": "art mm: origin at the picture's top-left corner, x right, y down",
        "style": "structure",
        "frame": {k: (v is not None) for k, v in frame.items()},
        "outer": draft_ring(np.asarray(Pf.exterior.coords), frame, cfg),
        "holes": holes,
        "ignored": [],
        "objects": [],
        "accept_thin": [],
        "notes": [f"separate piece of picture not joined to the main outline: area {c['area']} mm2 near {np.round(np.mean(c['pts'], axis=0), 1).tolist()}" for c in others],
    }


# ----------------------------------------------------------------------------- views

def draw_views(w, rgba, B, ev, draft, cfg, tiles=True):
    ppm = w.ppm
    sdir = w.p("survey")
    (sdir / "tiles").mkdir(parents=True, exist_ok=True)
    tint = rgba.copy()
    m = B & (rgba[..., 3] > 127)
    tint[m, :3] = (0.45 * tint[m, :3] + 0.55 * np.array([255, 0, 200])).astype(np.uint8)
    Image.fromarray(tint).save(w.p("bleed.png"))
    Wmm, Hmm = w.meta["art_mm"]

    def decorate(v, labels=True):
        for c in ev["alpha"]:
            v.poly(c["pts"], (0, 170, 255, 255), w=1)
        for c in ev["evidence"]:
            v.poly(c["pts"], (255, 120, 0, 255), w=2)
        fl = w.meta["frame_lines"]
        if fl.get("left") is not None:
            v.poly([[fl["left"], -5], [fl["left"], Hmm + 5]], (120, 120, 120, 200), w=1, closed=False)
        if fl.get("right") is not None:
            v.poly([[fl["right"], -5], [fl["right"], Hmm + 5]], (120, 120, 120, 200), w=1, closed=False)
        if fl.get("bottom") is not None:
            v.poly([[-5, fl["bottom"]], [Wmm + 5, fl["bottom"]]], (120, 120, 120, 200), w=1, closed=False)
        rings = [("o", draft["outer"])] + [(f"h{k + 1}.", h["path"]) for k, h in enumerate(draft["holes"])]
        for tag, ring in rings:
            pts = [r[:2] for r in ring]
            v.dots(pts, (20, 20, 20, 255), r=3)
            if labels:
                for k, r in enumerate(ring):
                    if v.x0 - 0.5 <= r[0] <= v.x1 + 0.5 and v.y0 - 0.5 <= r[1] <= v.y1 + 0.5:
                        v.text(r[:2], f"{tag if tag != 'o' else ''}{k}{r[2]}", size=11)

    s_over = min(1600 / Wmm, 1100 / Hmm)
    v = View(tint, ppm, -1, -1, Wmm + 1, Hmm + 1, s_over)
    decorate(v, labels=False)
    v.save(sdir / "overview.png")
    index = []
    if tiles:
        s = cfg["views"]["survey_px_per_mm"]
        tw, th = cfg["views"]["tile_mm"]
        from shapely.geometry import LineString, box
        lines = [LineString(c["pts"]) for c in ev["alpha"]] + [LineString(c["pts"]) for c in ev["evidence"]]
        for k, (x0, y0, x1, y1) in enumerate(tiles_along((-0.8, -0.8, Wmm + 0.8, Hmm + 0.8), (tw, th), overlap=1.0)):
            bx = box(x0, y0, x1, y1)
            if not any(l.intersects(bx) for l in lines):
                continue
            v = View(rgba, ppm, x0, y0, x1, y1, s)
            decorate(v)
            name = f"tile_{k:03d}_x{x0:g}_y{y0:g}.png"
            v.save(sdir / "tiles" / name)
            index.append({"file": f"survey/tiles/{name}", "window_mm": [x0, y0, x1, y1]})
    write_json(sdir / "tiles.json", index)
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--config")
    ap.add_argument("--no-tiles", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    w = Work(a.work)
    rgba = w.art_rgba()
    ppm = w.ppm
    inside, B, dist, nx, ny = find_band(rgba, ppm, cfg)
    ac = alpha_contours(rgba[..., 3].astype(np.float32) / 255.0, ppm)
    deps = [depth_along(c, B, inside, ppm, cfg) for c in ac]
    E = evidence_mask(inside, deps, ppm, inside.shape)
    Image.fromarray((E * 255).astype(np.uint8)).save(w.p("evidence_mask.png"))
    Image.fromarray((B * 255).astype(np.uint8)).save(w.p("band_mask.png"))
    # second guess: where fine texture begins (flat or blurred bands that are not exact copies)
    tex, flat, streak, lum = texture_maps(rgba, inside, nx, ny, dist, ppm, cfg)
    Image.fromarray(texture_picture(rgba, inside, tex, flat, streak, lum)).save(w.p("texture.png"))
    Image.fromarray((streak * 255).astype(np.uint8)).save(w.p("streak_mask.png"))
    tdeps = [(c, n, None, texture_depth_along(c, n, tex, inside, ppm, cfg)) for c, n, r, dp in deps]
    Et = evidence_mask(inside, tdeps, ppm, inside.shape)
    ev = {
        "ppm": ppm,
        "alpha": [{"pts": np.round((c + 0.5) / ppm, 4).tolist(), "depth_raw_mm": np.round(r / ppm, 3).tolist(), "depth_mm": np.round(dp / ppm, 3).tolist(),
                   "texture_depth_mm": np.round(td[3] / ppm, 3).tolist()}
                  for (c, n, r, dp), td in zip(deps, tdeps)],
        "evidence": contours_mm(E, ppm, 0.05),
        "evidence_texture": contours_mm(Et, ppm, 0.05),
    }
    alld = np.concatenate([d[3] for d in deps]) / ppm if deps else np.zeros(1)
    ev["band_depth_mm"] = {"median": round(float(np.median(alld)), 3), "p90": round(float(np.percentile(alld, 90)), 3),
                           "share_with_band": round(float((alld > 0.05).mean()), 3)}
    write_json(w.p("evidence.json"), ev, indent=None)
    draft = build_draft(ev, w.meta, cfg, ppm)
    write_json(w.p("draft.json"), draft)
    idx = draw_views(w, rgba, B, ev, draft, cfg, tiles=not a.no_tiles)
    print(f"band depth along the picture edge: {ev['band_depth_mm']}")
    print(f"evidence contours: {len(ev['evidence'])}; draft outer vertices {len(draft['outer'])}, hole candidates {len(draft['holes'])}: "
          f"{[(h['name'], h['narrow_side_mm'], h['cut']) for h in draft['holes']]}")
    for n in draft["notes"]:
        print("note:", n)
    print(f"views: {w.p('survey/overview.png')} and {len(idx)} tiles in {w.p('survey/tiles')}")
    print(f"texture picture (green = texture, grey = flat, magenta = streaks along the outward direction): {w.p('texture.png')}")


if __name__ == "__main__":
    main()
