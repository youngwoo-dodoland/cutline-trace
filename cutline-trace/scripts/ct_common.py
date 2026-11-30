"""cutline-trace shared code: settings, work folder, Bezier paths, curve fitting, drawing helpers.

Coordinates everywhere are "art mm": origin at the top-left corner of the layer picture, x to the
right, y downward, in millimetres. ppm = pixels per mm (meta.json); pixel i spans [i, i+1) / ppm mm, so
its centre is at (i + 0.5) / ppm mm.

A path is a list of segments. A segment is {"t": "l", "p": [p0, p1]} or {"t": "c", "p": [p0, p1, p2, p3]}
with points [x, y]. A closed path ends where it starts.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
for _s in (sys.stdout, sys.stderr):                      # Korean text must print on any console code page
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import json
import math
from pathlib import Path

import numpy as np

SKILL = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------------- settings and files

def load_config(override: str | None = None) -> dict:
    cfg = json.loads((SKILL / "config.json").read_text(encoding="utf-8"))
    if override:
        extra = json.loads(Path(override).read_text(encoding="utf-8"))
        for k, v in extra.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write_json(p, data, indent=1):
    Path(p).write_text(json.dumps(data, ensure_ascii=False, indent=indent), encoding="utf-8")


class Work:
    """The work folder of one layer: <out>/work/<layer>/."""

    def __init__(self, work_dir):
        self.dir = Path(work_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.dir / "meta.json"
        self.meta = read_json(self.meta_path) if self.meta_path.exists() else {}

    def p(self, name):
        return self.dir / name

    @property
    def ppm(self):
        return float(self.meta["ppm"])

    def art_rgba(self):
        from PIL import Image
        return np.asarray(Image.open(self.p("art.png")).convert("RGBA"))

    def frame(self):
        """Frame lines of the outline (art mm): where left/right/bottom/top frame sides lie."""
        return self.meta["frame_lines"]


# ----------------------------------------------------------------------------- output page

def placement(meta, cfg):
    """Where the layer picture and its lines go on the output page.

    AI/PDF input: the page of the original file, and the picture exactly where it sat on that page
    (also when it reaches outside the artboard), so lines copied from the result can be pasted in
    place into the original file. PNG input: a new page of the picture plus a margin.
    Returns (page_w_pt, page_h_pt, f) where f(x_mm, y_mm) -> (X_pt, Y_pt), y measured down from the
    page's top-left corner."""
    PTMM = 72.0 / 25.4
    W, H = meta["art_mm"]
    if meta.get("page_bbox_mm") and meta.get("page_pt"):
        bx0, by0, bx1, by1 = meta["page_bbox_mm"]
        sx, sy = (bx1 - bx0) / W, (by1 - by0) / H          # 1 except for pictures resampled to square pixels
        pw, ph = meta["page_pt"]
        return pw, ph, (lambda x, y: ((bx0 + sx * x) * PTMM, (by0 + sy * y) * PTMM))
    m = cfg["style"]["page_margin_mm"]
    return (W + 2 * m) * PTMM, (H + 2 * m) * PTMM, (lambda x, y: ((x + m) * PTMM, (y + m) * PTMM))


# ----------------------------------------------------------------------------- Bezier basics

def bez_pt(p, t):
    p = np.asarray(p, float)
    t = np.asarray(t, float)[..., None]
    mt = 1 - t
    return mt ** 3 * p[0] + 3 * mt ** 2 * t * p[1] + 3 * mt * t ** 2 * p[2] + t ** 3 * p[3]


def bez_d1(p, t):
    p = np.asarray(p, float)
    t = np.asarray(t, float)[..., None]
    mt = 1 - t
    return 3 * mt ** 2 * (p[1] - p[0]) + 6 * mt * t * (p[2] - p[1]) + 3 * t ** 2 * (p[3] - p[2])


def bez_d2(p, t):
    p = np.asarray(p, float)
    t = np.asarray(t, float)[..., None]
    return 6 * (1 - t) * (p[2] - 2 * p[1] + p[0]) + 6 * t * (p[3] - 2 * p[2] + p[1])


def seg_len(s, n=24):
    if s["t"] == "l":
        return float(math.dist(s["p"][0], s["p"][1]))
    q = bez_pt(s["p"], np.linspace(0, 1, n + 1))
    return float(np.hypot(*np.diff(q, axis=0).T).sum())


def seg_points(s, step=0.04):
    """Points along a segment, start included, end excluded."""
    if s["t"] == "l":
        a, b = np.asarray(s["p"][0], float), np.asarray(s["p"][1], float)
        return a[None, :]
    n = max(4, int(math.ceil(seg_len(s) / step)))
    return bez_pt(s["p"], np.linspace(0, 1, n + 1)[:-1])


def flatten(path, step=0.04, dense_lines=False):
    """Closed path -> (N, 2) ring without the repeated last point."""
    pts = []
    for s in path:
        if s["t"] == "l" and dense_lines:
            a, b = np.asarray(s["p"][0], float), np.asarray(s["p"][1], float)
            n = max(1, int(math.ceil(math.dist(a, b) / step)))
            pts.append(a + (b - a) * np.linspace(0, 1, n + 1)[:-1, None])
        else:
            pts.append(seg_points(s, step))
    return np.vstack(pts) if pts else np.zeros((0, 2))


def path_len(path):
    return sum(seg_len(s) for s in path)


def seg_dirs(s):
    """Unit tangent at the start and at the end of a segment."""
    p = [np.asarray(q, float) for q in s["p"]]
    if s["t"] == "l":
        d = p[1] - p[0]
        n = np.linalg.norm(d)
        d = d / n if n > 1e-12 else np.zeros(2)
        return d, d
    a = p[1] - p[0] if np.linalg.norm(p[1] - p[0]) > 1e-9 else (p[2] - p[0] if np.linalg.norm(p[2] - p[0]) > 1e-9 else p[3] - p[0])
    b = p[3] - p[2] if np.linalg.norm(p[3] - p[2]) > 1e-9 else (p[3] - p[1] if np.linalg.norm(p[3] - p[1]) > 1e-9 else p[3] - p[0])
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return (a / na if na > 1e-12 else np.zeros(2)), (b / nb if nb > 1e-12 else np.zeros(2))


def turn_angles(path):
    """Turning angle in degrees at the start node of every segment (between previous end and this start)."""
    out = []
    n = len(path)
    for i in range(n):
        _, a = seg_dirs(path[i - 1])
        b, _ = seg_dirs(path[i])
        c = float(np.clip(a @ b, -1, 1))
        out.append(math.degrees(math.acos(c)))
    return np.array(out)


def signed_area(ring):
    r = np.asarray(ring, float)
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


# ----------------------------------------------------------------------------- curve fitting (Schneider)

def _chord_params(d):
    L = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(d, axis=0).T))])
    return L / L[-1] if L[-1] > 0 else np.linspace(0, 1, len(d))


def _gen_bezier(d, u, t1, t2):
    p0, p3 = d[0], d[-1]
    A1 = t1[None, :] * (3 * (1 - u) ** 2 * u)[:, None]
    A2 = t2[None, :] * (3 * (1 - u) * u ** 2)[:, None]
    C = np.array([[np.sum(A1 * A1), np.sum(A1 * A2)], [np.sum(A1 * A2), np.sum(A2 * A2)]])
    base = bez_pt([p0, p0, p3, p3], u)
    tmp = d - base
    X = np.array([np.sum(A1 * tmp), np.sum(A2 * tmp)])
    det = C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]
    seg = float(np.linalg.norm(p3 - p0))
    a1 = a2 = 0.0
    if abs(det) > 1e-12:
        a1 = (X[0] * C[1, 1] - X[1] * C[0, 1]) / det
        a2 = (C[0, 0] * X[1] - C[1, 0] * X[0]) / det
    eps = 1e-6 * max(seg, 1e-9)
    if a1 < eps or a2 < eps or a1 > 2.0 * seg or a2 > 2.0 * seg:
        a1 = a2 = seg / 3.0
    return [p0, p0 + t1 * a1, p3 + t2 * a2, p3]


def _reparam(d, u, b):
    p = np.asarray(b)
    q = bez_pt(p, u)
    q1 = bez_d1(p, u)
    q2 = bez_d2(p, u)
    num = np.sum((q - d) * q1, axis=1)
    den = np.sum(q1 * q1, axis=1) + np.sum((q - d) * q2, axis=1)
    ok = np.abs(den) > 1e-12
    un = u.copy()
    un[ok] = u[ok] - num[ok] / den[ok]
    un = np.clip(un, 0, 1)
    if np.any(np.diff(un) < 0):
        return u
    return un


def _max_err(d, b, u):
    q = bez_pt(b, u)
    e = np.hypot(*(q - d).T)
    i = int(np.argmax(e))
    return float(e[i]), i


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _fit_rec(d, t1, t2, tol, depth=0):
    if len(d) == 2 or depth > 30:
        dist = np.linalg.norm(d[-1] - d[0]) / 3.0
        return [[d[0], d[0] + t1 * dist, d[-1] + t2 * dist, d[-1]]]
    u = _chord_params(d)
    b = _gen_bezier(d, u, t1, t2)
    err, split = _max_err(d, b, u)
    if err < tol:
        return [b]
    if err < tol * 6:
        for _ in range(25):
            u2 = _reparam(d, u, b)
            b = _gen_bezier(d, u2, t1, t2)
            err, split = _max_err(d, b, u2)
            if err < tol:
                return [b]
            u = u2
    split = int(np.clip(split, 1, len(d) - 2))
    tc = _unit(d[split - 1] - d[split + 1])
    if np.linalg.norm(tc) < 1e-12:
        tc = _unit(np.array([-(d[split + 1] - d[split - 1])[1], (d[split + 1] - d[split - 1])[0]]))
    return _fit_rec(d[: split + 1], t1, tc, tol, depth + 1) + _fit_rec(d[split:], -tc, t2, tol, depth + 1)


def fit_bezier(points, tol, t_start=None, t_end=None):
    """Open polyline -> list of cubic segments within tol (Schneider). Tangents: unit vectors pointing
    into the curve at the start (t_start) and back into the curve at the end (t_end)."""
    d = np.asarray(points, float)
    keep = np.concatenate([[True], np.hypot(*np.diff(d, axis=0).T) > 1e-7])
    d = d[keep]
    if len(d) < 2:
        return []
    k = min(len(d) - 1, max(1, len(d) // 12))
    t1 = _unit(d[k] - d[0]) if t_start is None else _unit(np.asarray(t_start, float))
    t2 = _unit(d[-1 - k] - d[-1]) if t_end is None else _unit(np.asarray(t_end, float))
    out = []
    for b in _fit_rec(d, t1, t2, tol):
        out.append({"t": "c", "p": [list(map(float, q)) for q in b]})
    return out


def smooth_polyline(pts, sigma, closed=False, keep_ends=True):
    """Gaussian smoothing along arc length (sigma in the same units as the points)."""
    from scipy.ndimage import gaussian_filter1d
    p = np.asarray(pts, float)
    if len(p) < 5 or sigma <= 0:
        return p
    step = np.median(np.hypot(*np.diff(p, axis=0).T)) or 1e-3
    s = sigma / step
    mode = "wrap" if closed else "nearest"
    q = np.column_stack([gaussian_filter1d(p[:, 0], s, mode=mode), gaussian_filter1d(p[:, 1], s, mode=mode)])
    if keep_ends and not closed:
        n = len(p)
        w = np.clip(np.arange(n) / max(1.0, 2 * s), 0, 1)
        w = np.minimum(w, w[::-1])[:, None]
        q = w * q + (1 - w) * p
    return q


def resample(pts, step, closed=False):
    p = np.asarray(pts, float)
    if closed:
        p = np.vstack([p, p[:1]])
    L = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if L[-1] <= 0:
        return p[:1]
    n = max(2, int(math.ceil(L[-1] / step)) + 1)
    t = np.linspace(0, L[-1], n)
    q = np.column_stack([np.interp(t, L, p[:, 0]), np.interp(t, L, p[:, 1])])
    return q[:-1] if closed else q


# ----------------------------------------------------------------------------- polygon -> clean path

def vectorize_ring(ring, line_min_mm=0.25, corner_deg=12.0, curve_tol=0.012, axis_snap_deg=1.0):
    """A ring from shapely (offset of a path flattened with short curve steps and single-edge lines)
    -> closed path of lines and cubic curves. Edges longer than line_min_mm are kept as straight
    lines; runs of short edges become curves; corners are kept sharp."""
    r = np.asarray(ring, float)
    if np.allclose(r[0], r[-1]):
        r = r[:-1]
    # drop duplicates and nearly collinear points on straight runs
    keep = [0]
    for i in range(1, len(r)):
        if np.linalg.norm(r[i] - r[keep[-1]]) > 1e-6:
            keep.append(i)
    r = r[keep]
    n = len(r)
    if n < 3:
        return []
    e = np.roll(r, -1, axis=0) - r                      # edge i: r[i] -> r[i+1]
    el = np.hypot(*e.T)
    is_line = el >= line_min_mm
    ang = np.degrees(np.arctan2(e[:, 1], e[:, 0]))
    turn = np.abs((ang - np.roll(ang, 1) + 180) % 360 - 180)   # at vertex i between edge i-1 and edge i
    corner = turn > corner_deg
    corner |= is_line | np.roll(is_line, 1)
    # node list: vertices that are corners split runs; curve runs fit between them
    idx = np.where(corner)[0]
    if len(idx) == 0:                                    # all smooth: split into 4 for fitting
        idx = np.array([0, n // 4, n // 2, 3 * n // 4])
        smooth_all = True
    else:
        smooth_all = False
    path = []
    for k in range(len(idx)):
        a = idx[k]
        b = idx[(k + 1) % len(idx)]
        span = list(range(a, b + 1)) if b > a else list(range(a, n)) + list(range(0, b + 1))
        if len(span) == 2 and is_line[a]:
            p0, p1 = r[span[0]], r[span[1]]
            path.append({"t": "l", "p": [list(map(float, p0)), list(map(float, p1))]})
            continue
        # a run of edges from a to b: straight edges inside it become lines, short ones curves
        cur = [span[0]]
        for j in range(len(span) - 1):
            i0 = span[j]
            if is_line[i0]:
                if len(cur) > 1:
                    path += _fit_run(r, cur, curve_tol, smooth_all)
                path.append({"t": "l", "p": [list(map(float, r[i0])), list(map(float, r[span[j + 1]]))]})
                cur = [span[j + 1]]
            else:
                cur.append(span[j + 1])
        if len(cur) > 1:
            path += _fit_run(r, cur, curve_tol, smooth_all)
    path = snap_axis(path, axis_snap_deg)
    return path


def _fit_run(r, idx, tol, smooth_all):
    pts = r[idx]
    if len(pts) == 2:
        return [{"t": "l", "p": [list(map(float, pts[0])), list(map(float, pts[1]))]}]
    t1 = t2 = None
    if smooth_all:
        n = len(r)
        t1 = _unit(r[(idx[0] + 1) % n] - r[(idx[0] - 1) % n])
        t2 = -_unit(r[(idx[-1] + 1) % n] - r[(idx[-1] - 1) % n])
    segs = fit_bezier(pts, tol, t1, t2)
    return segs


def snap_axis(path, deg):
    """Straight segments within deg of horizontal/vertical are made exact (endpoints shared)."""
    if deg <= 0 or not path:
        return path
    tan = math.tan(math.radians(deg))
    n = len(path)
    snaps = [None] * n
    for i, s in enumerate(path):
        if s["t"] != "l":
            continue
        (x0, y0), (x1, y1) = s["p"]
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        if dx > 1e-9 and dy / dx < tan:
            snaps[i] = ("h", (y0 + y1) / 2)
        elif dy > 1e-9 and dx / dy < tan:
            snaps[i] = ("v", (x0 + x1) / 2)
    return set_nodes(path, snaps)


def set_nodes(path, snaps):
    """Move the nodes of a closed path so that every snapped line lies exactly on its axis value.
    snaps[i] = ("h", y) | ("v", x) | None. Curve handles move with their end nodes."""
    n = len(path)
    nodes = [np.array(s["p"][0], float) for s in path]
    for i in range(n):
        a, b = snaps[i - 1], snaps[i]
        p = nodes[i].copy()
        for sn in (a, b):
            if sn is not None:
                if sn[0] == "h":
                    p[1] = sn[1]
                else:
                    p[0] = sn[1]
        nodes[i] = p
    out = []
    for i, s in enumerate(path):
        a, b = nodes[i], nodes[(i + 1) % n]
        if s["t"] == "l":
            out.append({"t": "l", "p": [a.tolist(), b.tolist()]})
        else:
            p = [np.array(q, float) for q in s["p"]]
            d0, d1 = a - p[0], b - p[3]
            out.append({"t": "c", "p": [a.tolist(), (p[1] + d0).tolist(), (p[2] + d1).tolist(), b.tolist()]})
    return out


def path_from_polygon_ring(ring, cfg):
    return vectorize_ring(ring, line_min_mm=0.25, corner_deg=12.0, curve_tol=0.012,
                          axis_snap_deg=cfg["straight"]["axis_snap_deg"])


def clean_path(path, min_len=1e-4):
    out = [s for s in path if seg_len(s) > min_len]
    for i in range(len(out)):
        out[i - 1]["p"][-1] = list(out[i]["p"][0])
    return out


def round_path(path, nd=4):
    return [{"t": s["t"], "p": [[round(float(q[0]), nd), round(float(q[1]), nd)] for q in s["p"]]} for s in path]


# ----------------------------------------------------------------------------- shapely glue

def polygon_of(outer, holes=(), step=0.04):
    from shapely.geometry import Polygon
    P = Polygon(flatten(outer, step)).buffer(0)
    for h in holes:
        P = P.difference(Polygon(flatten(h, step)).buffer(0))
    return P


def geoms(g):
    if g is None or g.is_empty:
        return []
    return [x for x in getattr(g, "geoms", [g]) if not x.is_empty and x.geom_type == "Polygon"]


# ----------------------------------------------------------------------------- drawing

def checker(W, H, step=12):
    from PIL import Image, ImageDraw
    cv = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    d = ImageDraw.Draw(cv)
    for yy in range(0, H, step):
        for xx in range(0, W, step):
            if (xx // step + yy // step) % 2:
                d.rectangle([xx, yy, xx + step - 1, yy + step - 1], fill=(226, 226, 226, 255))
    return cv


class View:
    """A window of the art in mm drawn at s px/mm, with helpers to draw mm geometry on it."""

    def __init__(self, art_rgba, ppm, x0, y0, x1, y1, s, ruler=True, fade=0.0):
        from PIL import Image
        self.x0, self.y0, self.x1, self.y1, self.s = x0, y0, x1, y1, s
        W, H = int(round((x1 - x0) * s)), int(round((y1 - y0) * s))
        self.W, self.H = W, H
        cv = checker(W, H, max(8, int(s * 0.25)))
        im = Image.fromarray(art_rgba)
        cx0, cy0 = x0 * ppm, y0 * ppm
        cx1, cy1 = x1 * ppm, y1 * ppm
        crop = im.transform((W, H), Image.AFFINE, ((cx1 - cx0) / W, 0, cx0, 0, (cy1 - cy0) / H, cy0),
                            resample=Image.NEAREST if s / ppm >= 2 else Image.BILINEAR)
        cv.alpha_composite(crop)
        if fade > 0:
            veil = Image.new("RGBA", (W, H), (255, 255, 255, int(255 * fade)))
            cv.alpha_composite(veil)
        self.cv = cv
        self.ruler = ruler

    def T(self, p):
        return ((p[0] - self.x0) * self.s, (p[1] - self.y0) * self.s)

    def layer(self):
        from PIL import Image
        return Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))

    def poly(self, pts, col, w=2, closed=True):
        from PIL import ImageDraw
        lay = self.layer()
        d = ImageDraw.Draw(lay)
        q = [self.T(p) for p in pts]
        if closed and len(q) > 2:
            q = q + [q[0]]
        if len(q) >= 2:
            d.line(q, fill=col, width=w, joint="curve")
        self.cv.alpha_composite(lay)

    def path(self, path, col, w=2, nodes=False, node_r=4):
        from PIL import ImageDraw
        lay = self.layer()
        d = ImageDraw.Draw(lay)
        for sg in path:
            q = [sg["p"][0], sg["p"][1]] if sg["t"] == "l" else bez_pt(sg["p"], np.linspace(0, 1, 40)).tolist()
            d.line([self.T(a) for a in q], fill=col, width=w, joint="curve")
        if nodes:
            ta = turn_angles(path) if len(path) > 1 else [0]
            for sg, t in zip(path, ta):
                a = self.T(sg["p"][0])
                if t > 20:
                    d.rectangle([a[0] - node_r, a[1] - node_r, a[0] + node_r, a[1] + node_r], outline=(0, 0, 0, 255), fill=(255, 255, 255, 255))
                else:
                    d.ellipse([a[0] - node_r, a[1] - node_r, a[0] + node_r, a[1] + node_r], outline=(0, 0, 0, 255), fill=(255, 214, 0, 255))
        self.cv.alpha_composite(lay)

    def dots(self, pts, col, r=3):
        from PIL import ImageDraw
        lay = self.layer()
        d = ImageDraw.Draw(lay)
        for p in pts:
            a = self.T(p)
            d.ellipse([a[0] - r, a[1] - r, a[0] + r, a[1] + r], fill=col)
        self.cv.alpha_composite(lay)

    def text(self, p, s, col=(0, 0, 0, 255), bg=(255, 255, 255, 210), size=13):
        from PIL import ImageDraw
        d = ImageDraw.Draw(self.cv)
        a = self.T(p)
        f = font(size)
        bb = d.textbbox((a[0] + 3, a[1] - size - 2), s, font=f)
        d.rectangle([bb[0] - 1, bb[1] - 1, bb[2] + 1, bb[3] + 1], fill=bg)
        d.text((a[0] + 3, a[1] - size - 2), s, fill=col, font=f)

    def finish(self):
        if self.ruler:
            draw_ruler(self)
        return self.cv

    def save(self, out):
        self.finish().convert("RGB").save(out)
        return out


_FONTS = {}
# Fonts are looked up by file name; Pillow searches the system font folders of Windows, macOS and Linux.
# Set the environment variable CUTLINE_FONT to a font file path to choose one yourself.
_KOREAN_FONTS = ("malgun.ttf", "AppleSDGothicNeo.ttc", "AppleGothic.ttf", "NanumGothic.ttf", "NotoSansCJK-Regular.ttc",
                 "NotoSansKR-Regular.otf", "NotoSansKR-Regular.ttf", "Arial Unicode.ttf")
_LATIN_FONTS = ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "Helvetica.ttc", "LiberationSans-Regular.ttf")
_KOREAN = {"ok": None}


def _find_font(size):
    from PIL import ImageFont
    import os
    own = os.environ.get("CUTLINE_FONT")
    if own:
        try:
            return ImageFont.truetype(own, size), True
        except OSError:
            pass
    for name in _KOREAN_FONTS:
        try:
            return ImageFont.truetype(name, size), True
        except OSError:
            continue
    for name in _LATIN_FONTS:
        try:
            return ImageFont.truetype(name, size), False
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size), False
    except TypeError:
        return ImageFont.load_default(), False


def font(size=13):
    if size not in _FONTS:
        f, ko = _find_font(size)
        _FONTS[size] = f
        if _KOREAN["ok"] is None:
            _KOREAN["ok"] = ko
    return _FONTS[size]


def korean_ok():
    """True when a font with Korean letters was found (picture labels are written in Korean, else English)."""
    font(13)
    return bool(_KOREAN["ok"])


def say(ko, en):
    return ko if korean_ok() else en


def label(s):
    """A name to draw: as it is when a Korean font was found, otherwise only its ASCII letters
    (so the picture never shows empty boxes); "-" when nothing is left."""
    if korean_ok():
        return s
    t = " ".join("".join(c for c in str(s) if 32 <= ord(c) < 127).split())
    return t or "-"


def draw_ruler(v):
    """mm ticks on all four borders; labelled every 1 mm when zoomed in, every 5 mm otherwise."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(v.cv)
    s = v.s
    minor = 0.5 if s >= 50 else 1.0
    label_every = 1.0 if s >= 50 else 5.0
    f = font(12)
    x = math.ceil(v.x0 / minor) * minor
    while x <= v.x1 + 1e-9:
        X = (x - v.x0) * s
        major = abs(x / label_every - round(x / label_every)) < 1e-6
        ln = 16 if major else 8
        d.line([(X, 0), (X, ln)], fill=(0, 0, 0, 255), width=2 if major else 1)
        d.line([(X, v.H - ln), (X, v.H)], fill=(0, 0, 0, 255), width=2 if major else 1)
        if major:
            d.text((X + 2, 14), f"{x:g}", fill=(0, 40, 160, 255), font=f)
        x += minor
    y = math.ceil(v.y0 / minor) * minor
    while y <= v.y1 + 1e-9:
        Y = (y - v.y0) * s
        major = abs(y / label_every - round(y / label_every)) < 1e-6
        ln = 16 if major else 8
        d.line([(0, Y), (ln, Y)], fill=(0, 0, 0, 255), width=2 if major else 1)
        d.line([(v.W - ln, Y), (v.W, Y)], fill=(0, 0, 0, 255), width=2 if major else 1)
        if major:
            d.text((18, Y + 1), f"{y:g}", fill=(0, 40, 160, 255), font=f)
        y += minor


def tiles_along(bounds, tile, overlap=1.0):
    """Tiles (x0, y0, x1, y1) covering bounds with a given tile size and overlap, in mm."""
    x0, y0, x1, y1 = bounds
    tw, th = tile
    out = []
    ys = np.arange(y0, max(y0 + 1e-6, y1 - overlap), th - overlap) if y1 - y0 > th else [y0 - (th - (y1 - y0)) / 2]
    xs = np.arange(x0, max(x0 + 1e-6, x1 - overlap), tw - overlap) if x1 - x0 > tw else [x0 - (tw - (x1 - x0)) / 2]
    for yy in ys:
        for xx in xs:
            out.append((round(float(xx), 2), round(float(yy), 2), round(float(xx) + tw, 2), round(float(yy) + th, 2)))
    return out


def item_boxes(r):
    """Boxes of one "ignored" / "review" item: "box": [x0, y0, x1, y1] or "boxes": [[...], [...]]
    (several similar blobs under one name)."""
    out = []
    if isinstance(r.get("box"), (list, tuple)) and len(r["box"]) == 4 and not isinstance(r["box"][0], (list, tuple)):
        out.append([float(v) for v in r["box"]])
    for b in r.get("boxes", []) or []:
        if isinstance(b, (list, tuple)) and len(b) == 4:
            out.append([float(v) for v in b])
    return out


def ignored_boxes(J, key="ignored"):
    """All boxes of the "ignored" (or "review") items of a judgement."""
    return [b for r in J.get(key, []) for b in item_boxes(r)]


def wrap_text(draw, text, fnt, width):
    """Split text into lines that fit `width` px (on spaces; long words are cut)."""
    words = str(text).split(" ")
    lines, cur = [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if draw.textlength(t, font=fnt) <= width or not cur:
            cur = t
            while draw.textlength(cur, font=fnt) > width and len(cur) > 1:
                k = len(cur)
                while k > 1 and draw.textlength(cur[:k], font=fnt) > width:
                    k -= 1
                lines.append(cur[:k])
                cur = cur[k:]
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return lines or [""]
