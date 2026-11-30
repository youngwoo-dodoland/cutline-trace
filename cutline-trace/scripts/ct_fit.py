"""Step 2 and 3. Turn the model's judgement into the outline (closed Bezier paths) and check it.

Usage:
  python ct_fit.py WORK_DIR [--judgement judgement.json] [--config FILE] [--no-tiles]

Reads WORK_DIR/judgement.json (see references/judgement-format.md), evidence.json, meta.json, art.png.
Writes:
  outline.json        {"outer": path, "holes": [{"name", "path"}], "pieces": [...], "report": {...}}
  check/overview.png  the outline on the picture
  check/tiles/*.png   zoomed views along the outline; check/tiles.json lists them with what is flagged in each ("flags": list of FLAG/CHECK lines, "n_flags": how many)
  check/report.txt    the numbers of step 3 (rule 10, 11, 12) and every flagged place

Piece types (the letter after a vertex names the piece from that vertex to the next one):
  L  straight edge, fitted to the edge evidence near the drawn line       (rule 5)
  X  straight line exactly as drawn (bridging a blob or a band, rule 2)   (rule 5)
  F  frame side: lies on the frame line of meta.json                      (rule 3, 14)
  T  follow the edge as a smooth curve                                    (rule 9)
  A  circular arc fitted to the edge (arches)                             (rule 9)
  S  smooth curve through the vertex, its "via" points and the next vertex, no edge fitting
Corners between pieces are exact intersections, so structures keep sharp corners (rule 6).
"""
import sys
sys.dont_write_bytecode = True

sys.path.insert(0, __import__("os").path.dirname(__file__))
from ct_common import (View, Work, bez_pt, fit_bezier, flatten, ignored_boxes, load_config, read_json, resample,  # noqa: E402
                       round_path, seg_len, signed_area, smooth_polyline, tiles_along, turn_angles, write_json)

import argparse
import math

import numpy as np

LINE_TYPES = ("L", "X", "F")


# ----------------------------------------------------------------------------- evidence

class Evidence:
    def __init__(self, w, ev, cfg):
        self.w, self.ev, self.cfg = w, ev, cfg
        self.cache = {}
        self._alpha_poly = None

    def alpha_region(self):
        if self._alpha_poly is None:
            from shapely.geometry import Polygon
            from shapely.ops import unary_union
            polys = []
            for c in self.ev["alpha"]:
                g = Polygon(c["pts"]).buffer(0)
                if g.area > 0.01:
                    polys.append(g)
            # even-odd: contours inside others are holes
            polys.sort(key=lambda g: -g.area)
            region = None
            for g in polys:
                if region is None:
                    region = g
                elif region.contains(g.representative_point()):
                    region = region.difference(g)
                else:
                    region = unary_union([region, g])
            self._alpha_poly = region
        return self._alpha_poly

    def lines(self, src):
        """Polylines (list of (N,2) arrays, closed) for an evidence source."""
        key = src if not isinstance(src, float) else round(src, 3)
        if key in self.cache:
            return self.cache[key]
        if src == "auto":
            out = [np.asarray(c["pts"], float) for c in self.ev["evidence"]]
        elif src == "texture":
            out = [np.asarray(c["pts"], float) for c in self.ev.get("evidence_texture", [])]
        else:
            d = 0.0 if src == "alpha" else float(src)
            g = self.alpha_region()
            if d > 0:
                g = g.buffer(-d, join_style=2, mitre_limit=5.0)
            out = []
            for p in getattr(g, "geoms", [g]):
                if p.is_empty:
                    continue
                out.append(np.asarray(p.exterior.coords, float))
                out += [np.asarray(i.coords, float) for i in p.interiors]
        out = [resample(c, 0.03, closed=True) for c in out if len(c) > 3]
        self.cache[key] = out
        return out

    def grad_map(self):
        if "grad" not in self.cache:
            from scipy import ndimage as ndi
            rgba = self.w.art_rgba().astype(np.float32)
            inside = rgba[..., 3] > 127
            rgb = rgba[..., :3].copy()
            _, (oy, ox) = ndi.distance_transform_edt(~inside, return_indices=True)
            rgb[~inside] = rgb[oy[~inside], ox[~inside]]
            G = np.zeros(inside.shape, np.float32)
            for ch in range(3):
                gx = ndi.gaussian_filter(rgb[..., ch], 0.8, order=(0, 1))
                gy = ndi.gaussian_filter(rgb[..., ch], 0.8, order=(1, 0))
                G += gx * gx + gy * gy
            self.cache["grad"] = np.sqrt(G)
        return self.cache["grad"]

    def grad_points(self, P, Q, corridor):
        """Strongest colour edge across the drawn line, sampled along it (for "edge": "grad")."""
        from scipy import ndimage as ndi
        G = self.grad_map()
        ppm = self.w.ppm
        P, Q = np.asarray(P, float), np.asarray(Q, float)
        L = np.linalg.norm(Q - P)
        u = (Q - P) / L
        nrm = np.array([-u[1], u[0]])
        ts = np.arange(0.0, L, 0.03)
        offs = np.arange(-corridor, corridor + 1e-9, 0.01)
        X = P[0] + ts[:, None] * u[0] + offs[None, :] * nrm[0]
        Y = P[1] + ts[:, None] * u[1] + offs[None, :] * nrm[1]
        prof = ndi.map_coordinates(G, [Y.ravel() * ppm - 0.5, X.ravel() * ppm - 0.5], order=1, mode="nearest").reshape(X.shape)
        j = np.argmax(prof, axis=1)
        strong = prof[np.arange(len(ts)), j] > np.percentile(prof, 60)
        pts = np.column_stack([X[np.arange(len(ts)), j], Y[np.arange(len(ts)), j]])
        return pts[strong]

    def grad_curve(self, P, Q, via, near, corridor):
        """For curves with "edge": "grad": the picture edge between P and Q moved inward by `near` mm,
        then at each point the strongest colour edge within +-corridor along the normal."""
        from scipy import ndimage as ndi
        poly, gap = trace_between(self.lines("alpha"), P, Q, via)
        if poly is None or len(poly) < 6:
            return None
        poly = resample(poly, 0.05)
        t = np.gradient(smooth_polyline(poly, 0.15), axis=0)
        t /= (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)
        n = np.column_stack([-t[:, 1], t[:, 0]])
        a = self.w.art_rgba()[..., 3].astype(np.float32) / 255.0
        ppm = self.w.ppm
        mid = len(poly) // 2
        probe = poly[mid] + n[mid] * 0.3
        inside = ndi.map_coordinates(a, [[probe[1] * ppm - 0.5], [probe[0] * ppm - 0.5]], order=1)[0] > 0.5
        if not inside:
            n = -n
        G = self.grad_map()
        offs = np.arange(near - corridor, near + corridor + 1e-9, 0.01)
        X = poly[:, 0][:, None] + offs[None, :] * n[:, 0][:, None]
        Y = poly[:, 1][:, None] + offs[None, :] * n[:, 1][:, None]
        prof = ndi.map_coordinates(G, [Y.ravel() * ppm - 0.5, X.ravel() * ppm - 0.5], order=1, mode="nearest").reshape(X.shape)
        j = np.argmax(prof, axis=1)
        pts = np.column_stack([X[np.arange(len(poly)), j], Y[np.arange(len(poly)), j]])
        return pts

    def cloud(self, src):
        k = ("cloud", src if not isinstance(src, float) else round(src, 3))
        if k not in self.cache:
            ls = self.lines(src)
            self.cache[k] = np.vstack(ls) if ls else np.zeros((0, 2))
        return self.cache[k]

    def cloud_tangents(self, src):
        """Unit direction of the evidence line at each cloud point (same order as cloud()). Each closed
        evidence line runs one way round, so the two sides of a narrow part run in opposite directions."""
        k = ("tang", src if not isinstance(src, float) else round(src, 3))
        if k not in self.cache:
            out = []
            for c in self.lines(src):
                t = np.roll(c, -2, axis=0) - np.roll(c, 2, axis=0)
                out.append(t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12))
            self.cache[k] = np.vstack(out) if out else np.zeros((0, 2))
        return self.cache[k]


def source_of(opts):
    e = opts.get("edge", "auto")
    if isinstance(e, (int, float)):
        return float(e)
    return e


# ----------------------------------------------------------------------------- piece fitting

def fit_line(P, Q, pts, cfg, tang=None):
    st = cfg["straight"]
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    L = np.linalg.norm(Q - P)
    u = (Q - P) / L
    nrm = np.array([-u[1], u[0]])
    rel = pts - P
    t = rel @ u
    dn = rel @ nrm
    skip = min(st["end_skip_mm"], 0.2 * L)
    sel = (t > skip) & (t < L - skip) & (np.abs(dn) < st["corridor_mm"])
    X = pts[sel]
    info = {"n": int(len(X))}
    if tang is not None and len(X) >= 12:
        # a part narrower than about twice the search band (a spire near its tip, a pole): the other side's
        # evidence lies in the band too and pulls the line over. The two sides run in opposite directions;
        # keep the side that lies nearer the drawn line.
        s_ = tang[sel] @ u
        g1, g2 = s_ > 0.5, s_ < -0.5
        if min(g1.sum(), g2.sum()) >= max(8, 0.1 * len(X)):
            m1, m2 = np.median(np.abs(dn[sel][g1])), np.median(np.abs(dn[sel][g2]))
            keep = g1 if m1 <= m2 else g2
            info["other_side_dropped"] = int((g2 if m1 <= m2 else g1).sum())
            X = X[keep]
            info["n"] = int(len(X))
    if len(X) < 6:
        return None, info
    c = X.mean(0)
    d = u.copy()
    inl = np.ones(len(X), bool)
    for _ in range(4):
        Y = X[inl]
        c = Y.mean(0)
        if len(Y) >= 3:
            w_, v = np.linalg.eigh(np.cov((Y - c).T))
            d = v[:, 1]
        if d @ u < 0:
            d = -d
        r = (X - c) @ np.array([-d[1], d[0]])
        mad = 1.4826 * np.median(np.abs(r - np.median(r[inl])))
        inl = np.abs(r) < max(0.04, 2.5 * mad)
        if inl.sum() < 6:
            break
    # rule 5: a line drawn within axis_intent_deg of horizontal/vertical is meant to be exactly so:
    # only its position is fitted (robust median of the edge points), never its angle
    ang = math.degrees(math.atan2(abs(u[1]), abs(u[0])))
    axis = "h" if ang < st["axis_intent_deg"] else ("v" if ang > 90 - st["axis_intent_deg"] else None)
    if axis:
        k = 1 if axis == "h" else 0
        vals = X[:, k]
        # the densest position, not the median: where a band was found only along part of the edge the
        # evidence splits into two levels, and the edge is the level most of it agrees on
        bins = np.arange(vals.min() - 0.02, vals.max() + 0.03, 0.01)
        hist, edges = np.histogram(vals, bins=bins)
        if len(hist) > 4:
            from scipy.ndimage import gaussian_filter1d
            hist = gaussian_filter1d(hist.astype(float), 2.0)
        med = float(edges[int(np.argmax(hist))] + 0.005)
        near = np.abs(vals - med) < 0.08
        med = float(np.median(vals[near])) if near.sum() >= 3 else float(np.median(vals))
        mad = 1.4826 * np.median(np.abs(vals[near] - med)) + 1e-6 if near.sum() >= 3 else 0.04
        inl = np.abs(vals - med) < max(0.04, 2.5 * mad)
        c = np.array([P[0], P[1]], float)
        c[k] = float(np.mean(vals[inl]))
        d = np.array([1.0, 0.0]) if axis == "h" else np.array([0.0, 1.0])
        if d @ u < 0:
            d = -d
    tt = (X[inl] - P) @ u
    bins = np.zeros(max(1, int(L / 0.1)), bool)
    idx = np.clip((tt / L * len(bins)).astype(int), 0, len(bins) - 1)
    bins[idx] = True
    cov = bins[int(len(bins) * skip / L): max(int(len(bins) * skip / L) + 1, int(len(bins) * (L - skip) / L))].mean()
    info["coverage"] = round(float(cov), 2)
    info["resid_p95"] = round(float(np.percentile(np.abs((X[inl] - c) @ np.array([-d[1], d[0]])), 95)), 3)
    info["pts"] = X[inl]
    if cov < st["min_coverage"]:
        return None, info
    return (c, d), info


def axis_snap_line(line, deg):
    c, d = line
    ang = math.degrees(math.atan2(abs(d[1]), abs(d[0])))
    if ang < deg:
        return (c, np.array([1.0 if d[0] >= 0 else -1.0, 0.0])), "h"
    if ang > 90 - deg:
        return (c, np.array([0.0, 1.0 if d[1] >= 0 else -1.0])), "v"
    return line, None


def nearest_on(poly, p):
    d = np.hypot(*(poly - p).T)
    i = int(np.argmin(d))
    return i, float(d[i])


def sub_path(poly, i, j, via=()):
    """Sub-path of a closed polyline from index i to j, choosing the way that passes the via points
    (or the shorter way)."""
    n = len(poly)
    fwd = np.arange(i, j + 1) if j >= i else np.concatenate([np.arange(i, n), np.arange(0, j + 1)])
    bwd = np.arange(i, j - 1, -1) if i >= j else np.concatenate([np.arange(i, -1, -1), np.arange(n - 1, j - 1, -1)])
    if via:
        def score(ix):
            q = poly[ix]
            return sum(np.min(np.hypot(*(q - np.asarray(v)).T)) for v in via)
        best = fwd if score(fwd) <= score(bwd) else bwd
    else:
        best = fwd if len(fwd) <= len(bwd) else bwd
    return poly[best]


def trace_between(ev_lines, P, Q, via):
    """Evidence polyline from near P to near Q (on the contour passing closest to both)."""
    best = None
    for poly in ev_lines:
        i, di = nearest_on(poly, P)
        j, dj = nearest_on(poly, Q)
        dv = sum(nearest_on(poly, np.asarray(v))[1] for v in via)
        s = di + dj + dv
        if best is None or s < best[0]:
            best = (s, poly, i, j, di, dj)
    if best is None:
        return None, 1e9
    s, poly, i, j, di, dj = best
    return sub_path(poly, i, j, via), max(di, dj)


def despike(poly, window):
    """Remove narrow bumps (smear spikes) from an edge polyline: offsets from a broad baseline are
    median-filtered over `window` mm along the line."""
    from scipy.ndimage import median_filter
    p = resample(poly, 0.02)
    if len(p) < 9:
        return poly
    base = smooth_polyline(p, window)
    t = np.gradient(base, axis=0)
    t /= (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)
    n = np.column_stack([-t[:, 1], t[:, 0]])
    off = np.sum((p - base) * n, axis=1)
    k = max(3, int(round(window / 0.02)) | 1)
    med = median_filter(off, size=k, mode="nearest")
    q = base + med[:, None] * n
    q[0], q[-1] = p[0], p[-1]
    return q


def trim_poly(poly, a, b, P=None, Q=None):
    """Leave out the evidence within a mm of the start vertex P and within b mm of the end vertex Q
    (straight distance, so wiggles near a corner go however long they are). The longest remaining
    run is kept; the curve is then carried straight to the corner."""
    if a <= 0 and b <= 0:
        return poly
    P = poly[0] if P is None else np.asarray(P, float)
    Q = poly[-1] if Q is None else np.asarray(Q, float)
    keep = (np.hypot(*(poly - P).T) > a) & (np.hypot(*(poly - Q).T) > b)
    if keep.sum() < 4:
        return poly
    best, cur, start = (0, 0), 0, 0
    for i, k in enumerate(keep):
        if k:
            if cur == 0:
                start = i
            cur += 1
            if cur > best[1] - best[0]:
                best = (start, i + 1)
        else:
            cur = 0
    return poly[best[0]:best[1]]


def fit_circle(X):
    x, y = X[:, 0], X[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    r = math.sqrt(max(1e-9, sol[2] + cx ** 2 + cy ** 2))
    c = np.array([cx, cy])
    for _ in range(20):                       # geometric refinement (Gauss-Newton)
        d = X - c
        rr = np.hypot(*d.T) + 1e-12
        J = np.column_stack([-d[:, 0] / rr, -d[:, 1] / rr, -np.ones(len(X))])
        res = rr - r
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        c = c + step[:2]
        r = r + step[2]
        if np.linalg.norm(step) < 1e-7:
            break
    resid = np.abs(np.hypot(*(X - c).T) - r)
    return c, r, resid


def fit_circle_robust(X):
    """Circle fit that drops stray points (wiggles at the ends, smear spikes) in three rounds."""
    keep = np.ones(len(X), bool)
    c, r, resid = fit_circle(X)
    for _ in range(3):
        mad = 1.4826 * np.median(resid[keep]) + 1e-6
        k2 = resid < max(0.05, 3.0 * mad)
        if k2.sum() < 8 or k2.sum() == keep.sum():
            break
        keep = k2
        c, r, _ = fit_circle(X[keep])
        resid = np.abs(np.hypot(*(X - c).T) - r)
    return c, r, resid, keep


def fit_ellipse_axis(X):
    """Axis-aligned ellipse A x^2 + C y^2 + D x + E y = 1 (in centred, scaled coordinates); robust rounds."""
    m = X.mean(0)
    sc = max(np.ptp(X[:, 0]), np.ptp(X[:, 1]), 1e-6)
    keep = np.ones(len(X), bool)
    res = None
    for _ in range(4):
        Y = (X[keep] - m) / sc
        M = np.column_stack([Y[:, 0] ** 2, Y[:, 1] ** 2, Y[:, 0], Y[:, 1]])
        sol, *_ = np.linalg.lstsq(M, np.ones(len(Y)), rcond=None)
        A, C, D, E = sol
        if A <= 0 or C <= 0:
            return None
        cx, cy = -D / (2 * A), -E / (2 * C)
        F = 1 + A * cx ** 2 + C * cy ** 2
        a, b = math.sqrt(F / A), math.sqrt(F / C)
        c = m + sc * np.array([cx, cy])
        a, b = a * sc, b * sc
        res = ellipse_resid(X, c, a, b)
        mad = 1.4826 * np.median(res[keep]) + 1e-6
        k2 = res < max(0.05, 3.0 * mad)
        if k2.sum() < 8 or k2.sum() == keep.sum():
            break
        keep = k2
    return c, a, b, res, keep


def ellipse_resid(X, c, a, b):
    """Approximate distance from points to an axis-aligned ellipse (radial in normalised space, rescaled)."""
    u = (X[:, 0] - c[0]) / a
    v = (X[:, 1] - c[1]) / b
    t = np.arctan2(v, u)
    best = None
    for it in range(6):                      # refine the closest parameter by Newton steps
        px, py = c[0] + a * np.cos(t), c[1] + b * np.sin(t)
        dx, dy = -a * np.sin(t), b * np.cos(t)
        ex, ey = X[:, 0] - px, X[:, 1] - py
        g = ex * dx + ey * dy
        h = dx * dx + dy * dy - (ex * (-a * np.cos(t)) + ey * (-b * np.sin(t)))
        t = t + g / np.where(np.abs(h) > 1e-12, h, 1e-12)
    px, py = c[0] + a * np.cos(t), c[1] + b * np.sin(t)
    return np.hypot(X[:, 0] - px, X[:, 1] - py)


def arc_segments(c, r, a0, a1):
    """Cubic Bezier segments for the arc from angle a0 to a1 (radians, signed sweep a1 - a0)."""
    sweep = a1 - a0
    n = max(1, int(math.ceil(abs(sweep) / (math.pi / 2) - 1e-9)))
    out = []
    for k in range(n):
        t0 = a0 + sweep * k / n
        t1 = a0 + sweep * (k + 1) / n
        dt = t1 - t0
        h = 4.0 / 3.0 * math.tan(dt / 4.0) * r
        p0 = c + r * np.array([math.cos(t0), math.sin(t0)])
        p3 = c + r * np.array([math.cos(t1), math.sin(t1)])
        p1 = p0 + h * np.array([-math.sin(t0), math.cos(t0)])
        p2 = p3 - h * np.array([-math.sin(t1), math.cos(t1)])
        out.append({"t": "c", "p": [p0.tolist(), p1.tolist(), p2.tolist(), p3.tolist()]})
    return out


def catmull_bezier(pts):
    """Smooth curve through points (centripetal-free uniform Catmull-Rom) as cubic segments."""
    P = [np.asarray(p, float) for p in pts]
    if len(P) == 2:
        return [{"t": "l", "p": [P[0].tolist(), P[1].tolist()]}]
    ext = [P[0] + (P[0] - P[1])] + P + [P[-1] + (P[-1] - P[-2])]
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        out.append({"t": "c", "p": [p1.tolist(), (p1 + (p2 - p0) / 6).tolist(), (p2 - (p3 - p1) / 6).tolist(), p2.tolist()]})
    return out


# ----------------------------------------------------------------------------- ring assembly

def parse_ring(raw):
    out = []
    for v in raw:
        x, y = float(v[0]), float(v[1])
        t = v[2] if len(v) > 2 and isinstance(v[2], str) else "L"
        opts = v[3] if len(v) > 3 and isinstance(v[3], dict) else (v[2] if len(v) > 2 and isinstance(v[2], dict) else {})
        out.append({"p": np.array([x, y]), "t": t.upper(), "o": dict(opts)})
    return out


def frame_side_of(P, Q, frame, tol=1.0):
    for side in ("left", "right"):
        v = frame.get(side)
        if v is not None and abs(P[0] - v) < tol and abs(Q[0] - v) < tol:
            return side
    for side in ("bottom", "top"):
        v = frame.get(side)
        if v is not None and abs(P[1] - v) < tol and abs(Q[1] - v) < tol:
            return side
    return None


def build_ring(raw, ev, cfg, frame, warnings, ring_name, nature=False):
    st = cfg["straight"]
    cv = cfg["curve"]
    V = parse_ring(raw)
    n = len(V)
    pieces = []
    for k in range(n):
        a, b = V[k], V[(k + 1) % n]
        P, Q = a["p"], b["p"]
        t, o = a["t"], a["o"]
        pc = {"k": k, "t": t, "o": o, "P": P, "Q": Q, "ring": ring_name}
        src = source_of(o)
        if t == "F":
            side = o.get("side") or frame_side_of(P, Q, frame)
            if side is None:
                warnings.append(f"{ring_name} piece {k}: F but not on a frame line; drawn as X")
                pc["t"] = t = "X"
            else:
                v = frame[side]
                if side in ("left", "right"):
                    pc["line"] = (np.array([v, (P[1] + Q[1]) / 2]), np.array([0.0, 1.0 if Q[1] >= P[1] else -1.0]))
                else:
                    pc["line"] = (np.array([(P[0] + Q[0]) / 2, v]), np.array([1.0 if Q[0] >= P[0] else -1.0, 0.0]))
                pc["fixed"] = True
                pc["axis"] = "v" if side in ("left", "right") else "h"
                pc["side"] = side
        if t == "L":
            cloud = ev.grad_points(P, Q, st["corridor_mm"]) if src == "grad" else ev.cloud(src)
            line, info = fit_line(P, Q, cloud, cfg, tang=None if src == "grad" else ev.cloud_tangents(src))
            pc["fit"] = {k_: v_ for k_, v_ in info.items() if k_ != "pts"}
            pc["evid"] = info.get("pts")
            if info.get("other_side_dropped"):
                warnings.append(f"{ring_name} piece {k} (L {np.round(P, 2).tolist()} -> {np.round(Q, 2).tolist()}): the part is narrower than "
                                f"{2 * st['corridor_mm']:.1f} mm here, so the other side's edge was in the search band; only the side nearer the "
                                f"drawn line was used ({info['other_side_dropped']} points of the other side left out). Check the tip.")
            if line is None:
                warnings.append(f"{ring_name} piece {k} (L {np.round(P, 2).tolist()} -> {np.round(Q, 2).tolist()}): no edge found "
                                f"(points {info.get('n')}, coverage {info.get('coverage')}); drawn as given. If the line is right and only "
                                "broken by a blob, split it at the blob (L on the real edge, X across the blob) or keep it as X on purpose")
                t = pc["t"] = "X"
            else:
                pc["line"] = line
        if t == "X":
            d = (Q - P) / max(1e-9, np.linalg.norm(Q - P))
            pc["line"] = ((P + Q) / 2, d)
            pc["fixed"] = bool(o.get("fixed", False))
        if t in ("L", "X"):
            if o.get("snap", True):
                pc["line"], pc["axis"] = axis_snap_line(pc["line"], st["axis_snap_deg"])
            else:
                pc["axis"] = None
        if t in ("T", "A", "P"):
            via = [np.asarray(v, float) for v in o.get("via", [])]
            if src == "grad":
                poly = ev.grad_curve(P, Q, via, float(o.get("near", 0.5)), float(o.get("corridor", 0.35)))
                gap = 0.0 if poly is not None else 1e9
            else:
                poly, gap = trace_between(ev.lines(src), P, Q, via)
            if poly is None or gap > float(o.get("reach", st["corner_search_mm"] * 1.5)):
                warnings.append(f"{ring_name} piece {k} ({t}): edge not found near the vertices (gap {gap:.2f} mm); drawn as S")
                t = pc["t"] = "S"
            else:
                poly = trim_poly(poly, float(o.get("trim_start", o.get("trim", 0.0))), float(o.get("trim_end", o.get("trim", 0.0))), P, Q)
                pc["poly"] = poly
                pc["evid"] = poly
                if t == "A":
                    c, r, resid, keep = fit_circle_robust(poly)
                    pc["circle"] = (c, r, r)
                    pc["evid"] = poly[keep]
                    pc["fit"] = {"shape": "circle", "r": round(r, 3), "resid_p95": round(float(np.percentile(resid[keep], 95)), 3), "dropped": int((~keep).sum())}
                    if np.percentile(resid[keep], 95) > cv["arc_max_resid_mm"]:
                        el = fit_ellipse_axis(poly)
                        if el is not None:
                            ce, ae, be, rese, keepe = el
                            if np.percentile(rese[keepe], 95) <= cv["arc_max_resid_mm"]:
                                pc["circle"] = (ce, ae, be)
                                pc["evid"] = poly[keepe]
                                resid, keep = rese, keepe
                                pc["fit"] = {"shape": "ellipse", "a": round(ae, 3), "b": round(be, 3),
                                             "resid_p95": round(float(np.percentile(rese[keepe], 95)), 3), "dropped": int((~keepe).sum())}
                    if np.percentile(resid[keep], 95) > cv["arc_max_resid_mm"]:
                        warnings.append(f"{ring_name} piece {k} (A): edge is not a circle (p95 {np.percentile(resid, 95):.2f} mm); fitted as T")
                        pc["t"] = t = "T"
        if t == "S":
            pc["via"] = [P] + [np.asarray(v, float) for v in o.get("via", [])] + [Q]
        pieces.append(pc)
    return pieces


def apply_levels(all_pieces, cfg, judgement):
    """Rule 7: straight lines at (almost) the same height are put at exactly one height; same for x."""
    st = cfg["straight"]
    out = []
    for axis, k in (("h", 1), ("v", 0)):
        cand = [p for p in all_pieces if p.get("axis") == axis and p["t"] in LINE_TYPES]
        named = {}
        for p in cand:
            if p["o"].get("level"):
                named.setdefault(p["o"]["level"], []).append(p)
        groups = [(nm, g) for nm, g in named.items()]
        rest = sorted([p for p in cand if not p["o"].get("level") and np.linalg.norm(p["Q"] - p["P"]) >= st["level_min_length_mm"]],
                      key=lambda p: p["line"][0][k])
        cur = []
        for p in rest:
            if cur and abs(p["line"][0][k] - np.mean([q["line"][0][k] for q in cur])) > st["level_merge_mm"]:
                groups.append((None, cur))
                cur = []
            cur.append(p)
        if cur:
            groups.append((None, cur))
        for name_, g in groups:
            if len(g) < 2:
                continue
            fixed = [p for p in g if p.get("fixed")]
            if fixed:
                val = float(np.mean([p["line"][0][k] for p in fixed]))
            else:
                wts = np.array([np.linalg.norm(p["Q"] - p["P"]) for p in g])
                val = float(np.sum(wts * np.array([p["line"][0][k] for p in g])) / wts.sum())
            spread = max(p["line"][0][k] for p in g) - min(p["line"][0][k] for p in g)
            for p in g:
                c = p["line"][0].copy()
                c[k] = val
                p["line"] = (c, p["line"][1])
            out.append({"axis": axis, "value": round(val, 4), "pieces": [f"{p['ring']}:{p['k']}" for p in g], "spread_before_mm": round(spread, 3),
                        **({"name": name_} if name_ else {})})
    return out


def line_x_line(l1, l2):
    (c1, d1), (c2, d2) = l1, l2
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < math.sin(math.radians(8)):
        return None
    w = c2 - c1
    t = (w[0] * d2[1] - w[1] * d2[0]) / den
    return c1 + t * d1


def proj_line(line, p):
    c, d = line
    return c + ((p - c) @ d) * d


def line_x_poly(line, poly, near, radius):
    c, d = line
    nrm = np.array([-d[1], d[0]])
    s = (poly - c) @ nrm
    hits = []
    for i in range(len(poly) - 1):
        if s[i] == 0 or s[i] * s[i + 1] < 0:
            t = s[i] / (s[i] - s[i + 1]) if s[i] != s[i + 1] else 0.0
            q = poly[i] + t * (poly[i + 1] - poly[i])
            if np.linalg.norm(q - near) < radius:
                hits.append(q)
    if not hits:
        return None
    return min(hits, key=lambda q: np.linalg.norm(q - near))


def poly_x_poly(p1, p2, near, radius):
    from shapely.geometry import LineString, Point
    x = LineString(p1).intersection(LineString(p2))
    pts = []
    for g in getattr(x, "geoms", [x]):
        if g.is_empty:
            continue
        if g.geom_type == "Point":
            pts.append(np.array([g.x, g.y]))
        else:
            pts += [np.array(c) for c in g.coords]
    pts = [q for q in pts if np.linalg.norm(q - near) < radius]
    return min(pts, key=lambda q: np.linalg.norm(q - near)) if pts else None


def extend_poly(poly, length=0.8):
    if len(poly) < 3:
        return poly
    k = min(len(poly) - 1, 5)
    a = poly[0] - poly[k]
    a = a / (np.linalg.norm(a) + 1e-12)
    b = poly[-1] - poly[-1 - k]
    b = b / (np.linalg.norm(b) + 1e-12)
    return np.vstack([poly[0] + a * length, poly, poly[-1] + b * length])


def ell_param(c, a, b, p):
    return math.atan2((p[1] - c[1]) / b, (p[0] - c[0]) / a)


def circle_pts(pc):
    c, a, b = pc["circle"]
    poly = pc["poly"]
    ang = np.unwrap(np.arctan2((poly[:, 1] - c[1]) / b, (poly[:, 0] - c[0]) / a))
    a0, a1 = ang[0], ang[-1]
    ext = 0.8 / max(min(a, b), 1e-6)
    s = np.sign(a1 - a0) or 1.0
    t = np.linspace(a0 - s * ext, a1 + s * ext, 500)
    return np.column_stack([c[0] + a * np.cos(t), c[1] + b * np.sin(t)])


def geom_of(pc):
    if pc["t"] in LINE_TYPES:
        return ("line", pc["line"])
    if pc["t"] == "A":
        return ("poly", circle_pts(pc))
    if pc["t"] in ("T", "P"):
        return ("poly", extend_poly(pc["poly"]))
    return ("point", None)


def joints(pieces, cfg):
    """Corner point between piece k-1 and piece k: (end of k-1, start of k)."""
    r = cfg["straight"]["corner_search_mm"]
    n = len(pieces)
    out = []
    for k in range(n):
        a, b = pieces[k - 1], pieces[k]
        v = b["P"]
        ga, gb = geom_of(a), geom_of(b)
        q = None
        if ga[0] == "line" and gb[0] == "line":
            q = line_x_line(ga[1], gb[1])
            if q is not None and np.linalg.norm(q - v) > max(r, 1.5):
                q = None
            if q is None:
                out.append((proj_line(ga[1], v), proj_line(gb[1], v)))
                continue
        elif ga[0] == "line" and gb[0] == "poly":
            q = line_x_poly(ga[1], gb[1], v, r)
            if q is None:
                q = proj_line(ga[1], v)
        elif ga[0] == "poly" and gb[0] == "line":
            q = line_x_poly(gb[1], ga[1], v, r)
            if q is None:
                q = proj_line(gb[1], v)
        elif ga[0] == "poly" and gb[0] == "poly":
            q = poly_x_poly(ga[1], gb[1], v, r)
            if q is None:
                i, _ = nearest_on(ga[1], v)
                j, _ = nearest_on(gb[1], v)
                q = (ga[1][i] + gb[1][j]) / 2
        elif ga[0] == "line":
            q = proj_line(ga[1], v)
        elif gb[0] == "line":
            q = proj_line(gb[1], v)
        else:
            q = v
        out.append((q, q))
    return out


def piece_segments(pc, A, B, cfg, nature):
    t = pc["t"]
    A, B = np.asarray(A, float), np.asarray(B, float)
    if np.linalg.norm(B - A) < 1e-6:
        return []
    if t in LINE_TYPES:
        return [{"t": "l", "p": [A.tolist(), B.tolist()]}]
    tol = pc["o"].get("tol", cfg["curve"]["nature_fit_tol_mm"] if nature else cfg["curve"]["fit_tol_mm"])
    if t == "A":
        c, ra, rb = pc["circle"]
        a0 = ell_param(c, ra, rb, A)
        a1 = ell_param(c, ra, rb, B)
        mid = pc["poly"][len(pc["poly"]) // 2]
        am = ell_param(c, ra, rb, mid)
        cand = []
        for sweep in (((a1 - a0) % (2 * math.pi)), ((a1 - a0) % (2 * math.pi)) - 2 * math.pi):
            ang = a0 + sweep / 2
            cand.append((abs(((ang - am + math.pi) % (2 * math.pi)) - math.pi), sweep))
        sweep = min(cand)[1]
        segs = arc_segments(np.zeros(2), 1.0, a0, a0 + sweep)
        for sg in segs:                            # unit circle -> ellipse (affine, exact for Beziers)
            sg["p"] = [[c[0] + ra * q[0], c[1] + rb * q[1]] for q in sg["p"]]
        segs[0]["p"][0] = A.tolist()
        segs[-1]["p"][3] = B.tolist()
        return segs
    if t == "T":
        poly = pc["poly"]
        i, _ = nearest_on(poly, A)
        j, _ = nearest_on(poly, B)
        if j <= i:
            j = min(len(poly) - 1, i + 1)
        sub = poly[i:j + 1]
        dsp = float(pc["o"].get("despike", cfg["curve"]["nature_despike_mm"] if nature else cfg["curve"]["despike_mm"]))
        if dsp > 0:
            sub = despike(sub, dsp)
        sub = smooth_polyline(sub, float(pc["o"].get("smooth", cfg["curve"]["smooth_sigma_mm"])))
        sub = np.vstack([A, sub[1:-1], B]) if len(sub) > 2 else np.vstack([A, B])
        return fit_bezier(sub, tol)
    if t == "P":
        poly = pc["poly"]
        i, _ = nearest_on(poly, A)
        j, _ = nearest_on(poly, B)
        if j <= i:
            j = min(len(poly) - 1, i + 1)
        sub = np.vstack([A, poly[i + 1:j], B]) if j > i + 1 else np.vstack([A, B])
        return auto_polyline(sub, cfg, pc["o"], nature)
    if t == "S":
        pts = [A] + list(pc["via"][1:-1]) + [B]
        return catmull_bezier(pts)
    return [{"t": "l", "p": [A.tolist(), B.tolist()]}]


def _dp(pts, tol):
    """Douglas-Peucker on an open polyline; returns kept indices."""
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        A, B = pts[a], pts[b]
        d = B - A
        L = np.linalg.norm(d)
        seg = pts[a + 1:b]
        if L < 1e-12:
            dist = np.hypot(*(seg - A).T)
        else:
            dist = np.abs((seg[:, 0] - A[0]) * d[1] - (seg[:, 1] - A[1]) * d[0]) / L
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = a + 1 + k
            keep[m] = True
            stack += [(a, m), (m, b)]
    return np.where(keep)[0]


def _chord_dev(q, a, b):
    A, B = q[a], q[b]
    d = B - A
    L = np.linalg.norm(d)
    seg = q[a:b + 1]
    if L < 1e-12:
        return float(np.max(np.hypot(*(seg - A).T)))
    return float(np.max(np.abs((seg[:, 0] - A[0]) * d[1] - (seg[:, 1] - A[1]) * d[0]) / L))


def auto_polyline(sub, cfg, o, nature):
    """Evidence stretch -> straight lines (axis-snapped, corners as intersections) and smooth curves.
    For detailed structures where the edge evidence is good (piece type P)."""
    st = cfg["straight"]
    tol = float(o.get("tol", cfg["curve"]["auto_dp_mm"]))
    min_seg = cfg["checks"]["min_segment_mm"]
    q = resample(sub, 0.02)
    dsp = float(o.get("despike", cfg["curve"]["auto_despike_mm"]))
    if dsp > 0:
        q = despike(q, dsp)
    q = smooth_polyline(q, float(o.get("smooth", 0.03)))
    q[0], q[-1] = sub[0], sub[-1]
    idx = list(_dp(q, tol))
    line_dev = float(o.get("line_dev", cfg["curve"]["auto_line_dev_mm"]))
    kinds = ["l" if _chord_dev(q, idx[k], idx[k + 1]) <= line_dev else "c" for k in range(len(idx) - 1)]

    def axis_of(k):
        u = q[idx[k + 1]] - q[idx[k]]
        ang = math.degrees(math.atan2(abs(u[1]), abs(u[0])))
        return "h" if ang < st["axis_intent_deg"] else ("v" if ang > 90 - st["axis_intent_deg"] else None)

    # a small step between two parallel axis lines (offset < min_seg) is not kept as a step: the two
    # lines become one (rule 5 straight edges, rule 12 no tiny pieces); the same for two touching
    # parallel axis lines
    forced = {}                                   # (start, end) of merged axis lines -> "h" | "v"
    merged = True
    while merged:
        merged = False
        for k in range(len(kinds) - 1):
            ax = forced.get((idx[k], idx[k + 1])) or axis_of(k)
            if kinds[k] == "l" and kinds[k + 1] == "l" and ax and ax == (forced.get((idx[k + 1], idx[k + 2])) or axis_of(k + 1)):
                forced[(idx[k], idx[k + 2])] = ax
                del idx[k + 1]; del kinds[k + 1]; merged = True; break
            if (k + 2 < len(kinds) and kinds[k] == "l" and kinds[k + 2] == "l" and ax
                    and ax == (forced.get((idx[k + 2], idx[k + 3])) or axis_of(k + 2))
                    and np.linalg.norm(q[idx[k + 2]] - q[idx[k + 1]]) < min_seg):
                forced[(idx[k], idx[k + 3])] = ax
                del idx[k + 1]; del idx[k + 1]; del kinds[k + 1]; del kinds[k + 1]; merged = True; break
    # drop vertices that leave an edge shorter than min_seg, choosing the one that costs least
    changed = True
    while changed and len(idx) > 2:
        changed = False
        lens = [np.linalg.norm(q[idx[k + 1]] - q[idx[k]]) for k in range(len(idx) - 1)]
        k = int(np.argmin(lens))
        if lens[k] >= min_seg:
            break
        cands = [m for m in (k, k + 1) if 0 < m < len(idx) - 1]
        if not cands:
            break
        best = min(cands, key=lambda m: _chord_dev(q, idx[m - 1], idx[m + 1]))
        del idx[best]
        changed = True
    kinds = ["l" if ((idx[k], idx[k + 1]) in forced or _chord_dev(q, idx[k], idx[k + 1]) <= line_dev) else "c" for k in range(len(idx) - 1)]
    # straight edges: fit and snap; corners between two straight edges become intersections
    lines = {}
    for k, kd in enumerate(kinds):
        if kd != "l":
            continue
        a, b = idx[k], idx[k + 1]
        P, Q = q[a], q[b]
        u = (Q - P) / max(1e-12, np.linalg.norm(Q - P))
        ang = math.degrees(math.atan2(abs(u[1]), abs(u[0])))
        X = q[a:b + 1]
        fa = forced.get((a, b))
        if fa == "h":
            ang = 0.0
        elif fa == "v":
            ang = 90.0
        if ang < st["axis_intent_deg"]:
            c = np.array([P[0], float(np.median(X[:, 1]))]); d = np.array([1.0 if u[0] >= 0 else -1.0, 0.0])
        elif ang > 90 - st["axis_intent_deg"]:
            c = np.array([float(np.median(X[:, 0])), P[1]]); d = np.array([0.0, 1.0 if u[1] >= 0 else -1.0])
        else:
            c, d = X.mean(0), u
        lines[k] = (c, d)
    nodes = [q[i].copy() for i in idx]
    for k in range(1, len(idx) - 1):
        if k - 1 in lines and k in lines:
            x = line_x_line(lines[k - 1], lines[k])
            if x is not None and np.linalg.norm(x - nodes[k]) < 0.4:
                nodes[k] = x
                continue
        for kk in (k - 1, k):
            if kk in lines:
                nodes[k] = proj_line(lines[kk], nodes[k])
    nodes[0], nodes[-1] = q[0], q[-1]
    out = []
    k = 0
    ctol = float(o.get("curve_tol", cfg["curve"]["nature_fit_tol_mm"] if nature else cfg["curve"]["fit_tol_mm"]))
    while k < len(kinds):
        if kinds[k] == "l":
            out.append({"t": "l", "p": [nodes[k].tolist(), nodes[k + 1].tolist()]})
            k += 1
            continue
        m = k
        while m < len(kinds) and kinds[m] == "c":
            m += 1
        seg = q[idx[k]:idx[m] + 1].copy()
        seg[0], seg[-1] = nodes[k], nodes[m]
        out += fit_bezier(seg, ctol)
        k = m
    return out


def assemble(pieces, cfg, nature, warnings=None, ring_name=""):
    J = joints(pieces, cfg)
    n = len(pieces)
    path = []
    spans = []
    for k in range(n):
        start = J[k][1]
        end = J[(k + 1) % n][0]
        s0 = len(path)
        path += piece_segments(pieces[k], start, end, cfg, nature)
        nxt = J[(k + 1) % n][1]
        if np.linalg.norm(nxt - end) > 1e-4:          # parallel neighbours: a short connector
            path.append({"t": "l", "p": [np.asarray(end).tolist(), np.asarray(nxt).tolist()]})
        spans.append((s0, len(path)))
    # exact joints
    for i in range(len(path)):
        path[i - 1]["p"][-1] = list(path[i]["p"][0])
    events = []
    path, spans = collapse_short(path, spans, cfg["checks"]["min_segment_mm"], pieces, events)
    if warnings is not None:
        quiet = 0
        for e in events:
            gone = not any(o == e["owner"] for o in e["owners_left"])
            if not e["tilted"] and not gone:
                quiet += 1                      # a small step inside a P/T piece: expected
                continue
            msg = (f"{ring_name}: a {e['len']} mm segment at {e['at']} (piece {e['piece']} {e['t']}) is shorter than "
                   f"{cfg['checks']['min_segment_mm']} mm and was removed; its neighbours now meet at its middle")
            if gone:
                msg += "; that piece is now gone"
            if e["tilted"]:
                msg += f"; {', '.join(e['tilted'])}"
            msg += (". If this was a ledge or step (for example one meeting a neighbouring arc), make it at least "
                    f"{cfg['checks']['min_segment_mm']} mm (move the vertices) or leave it out on purpose")
            warnings.append(msg)
        if quiet:
            warnings.append(f"{ring_name}: {quiet} segment(s) shorter than {cfg['checks']['min_segment_mm']} mm were merged into their neighbours "
                            "without removing a piece or turning a level/plumb line slanted (normal for small steps in curves and P pieces)")
    return path, spans


def _axis_of(s_):
    if s_["t"] != "l":
        return None
    dx, dy = abs(s_["p"][1][0] - s_["p"][0][0]), abs(s_["p"][1][1] - s_["p"][0][1])
    return "h" if dy < 1e-6 else ("v" if dx < 1e-6 else None)


def collapse_short(path, spans, min_len, pieces, events=None):
    """Rule 12 check "no piece shorter than 0.3 mm": a segment shorter than min_len is shrunk to its
    middle point (both neighbours stretch to it). Frame sides are never moved. Each removal is added to
    `events` (with the straight neighbours that stop being level or plumb because of it)."""
    from ct_common import seg_len
    owner = []
    for k, (a, b) in enumerate(spans):
        owner += [k] * (b - a)
    owner += [owner[-1] if owner else 0] * (len(path) - len(owner))
    fixed = [pieces[o]["t"] == "F" for o in owner]
    changed = True
    guard = 0
    while changed and len(path) > 3 and guard < 500:
        changed = False
        guard += 1
        lens = [seg_len(s_) for s_ in path]
        cand = [i for i in range(len(path)) if lens[i] < min_len and not fixed[i] and not fixed[i - 1] and not fixed[(i + 1) % len(path)]]
        if not cand:
            break
        i = min(cand, key=lambda k: lens[k])
        a = np.array(path[i]["p"][0]); b = np.array(path[i]["p"][-1]); m = (a + b) / 2
        n = len(path)
        prev, nxt = path[i - 1], path[(i + 1) % n]
        ax_before = (_axis_of(prev), _axis_of(nxt))
        dp, dn = m - np.array(prev["p"][-1]), m - np.array(nxt["p"][0])
        prev["p"][-1] = m.tolist()
        if prev["t"] == "c":
            prev["p"][2] = (np.array(prev["p"][2]) + dp).tolist()
        nxt["p"][0] = m.tolist()
        if nxt["t"] == "c":
            nxt["p"][1] = (np.array(nxt["p"][1]) + dn).tolist()
        if events is not None:
            tilted = [nm for nm, before, s_ in (("before", ax_before[0], prev), ("after", ax_before[1], nxt))
                      if before is not None and _axis_of(s_) is None]
            pk = pieces[owner[i]]
            ev_ = {"len": round(float(lens[i]), 3), "at": np.round(m, 2).tolist(), "piece": int(pk["k"]), "t": pk["t"], "owner": owner[i],
                   "tilted": [f"the {('level' if ax_before[0 if nm == 'before' else 1] == 'h' else 'plumb')} line {nm} it is now slanted" for nm in tilted]}
            events.append(ev_)
        del path[i]
        del owner[i]
        del fixed[i]
        if events is not None:
            ev_["owners_left"] = list(owner)
        changed = True
    # rebuild spans from owners
    new_spans = []
    for k in range(len(spans)):
        idx = [i for i, o in enumerate(owner) if o == k]
        new_spans.append((idx[0], idx[-1] + 1) if idx else (0, 0))
    return path, new_spans


# ----------------------------------------------------------------------------- checks

def piece_deviation(pc, segs):
    ev = pc.get("evid")
    if ev is None or len(segs) == 0 or len(ev) == 0:
        return None
    from shapely.geometry import LineString
    from shapely import distance, points
    pts = []
    for s in segs:
        pts.append(np.asarray([s["p"][0], s["p"][1]]) if s["t"] == "l" else bez_pt(s["p"], np.linspace(0, 1, 30)))
    line = LineString(np.vstack(pts))
    e = np.asarray(ev)
    if pc["t"] in ("T", "A") and len(e) > 8:            # leave the corner ends out
        L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(e, axis=0).T))])
        keep = (L > 0.15) & (L < L[-1] - 0.15)
        e = e[keep] if keep.sum() > 4 else e
    d = distance(points(e), line)
    return d


def ring_metrics(path, cfg):
    ck = cfg["checks"]
    L = sum(seg_len(s) for s in path)
    ta = turn_angles(path)
    lens = np.array([seg_len(s) for s in path])
    short = [(i, round(float(lens[i]), 3), np.round(path[i]["p"][0], 2).tolist()) for i in range(len(path)) if lens[i] < ck["min_segment_mm"]]
    rev = [(i, round(float(ta[i]), 1), np.round(path[i]["p"][0], 2).tolist()) for i in range(len(path)) if ta[i] > ck["reversal_deg"]]
    ra = int(np.sum(np.abs(ta - 90) <= ck["right_angle_tol_deg"]))
    axis = 0.0
    for s in path:
        if s["t"] == "l":
            dx, dy = abs(s["p"][1][0] - s["p"][0][0]), abs(s["p"][1][1] - s["p"][0][1])
            if min(dx, dy) < 1e-6:
                axis += seg_len(s)
    from shapely.geometry import Polygon
    ring = flatten(path, 0.03)
    valid = Polygon(ring).is_valid if len(ring) > 3 else False
    return {"nodes": len(path), "lines": sum(1 for s in path if s["t"] == "l"), "curves": sum(1 for s in path if s["t"] == "c"),
            "length_mm": round(L, 2), "nodes_per_10mm": round(len(path) / L * 10, 2) if L > 0 else 0,
            "right_angles": ra, "axis_share": round(axis / L, 3) if L > 0 else 0, "short_segments": short, "reversals": rev,
            "simple": bool(valid)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--judgement", default="judgement.json")
    ap.add_argument("--config")
    ap.add_argument("--no-tiles", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    w = Work(a.work)
    J = read_json(w.p(a.judgement))
    ev = Evidence(w, read_json(w.p("evidence.json")), cfg)
    frame = w.meta["frame_lines"]
    nature = J.get("style", "structure") == "nature"
    warnings = []
    rings = [("outer", J["outer"])] + [(h.get("name", f"hole{i + 1}"), h["path"]) for i, h in enumerate(J.get("holes", [])) if h.get("cut", True)]
    built = [(name, build_ring(raw, ev, cfg, frame, warnings, name, nature)) for name, raw in rings]
    levels = apply_levels([p for _, ps in built for p in ps], cfg, J)
    for l_ in levels:
        if l_.get("name") and l_["spread_before_mm"] > cfg["straight"]["level_warn_spread_mm"]:
            warnings.append(f"level \"{l_['name']}\": the lines put at one {'height' if l_['axis'] == 'h' else 'x'} ({', '.join(l_['pieces'])}) were "
                            f"{l_['spread_before_mm']} mm apart before; are they really one level? If the difference is real (more than "
                            f"{cfg['checks']['min_segment_mm']} mm), give them separate levels and note it in the list")
    out = {"layer": w.meta["layer"], "outer": None, "holes": [], "pieces": [], "levels": levels}
    allpaths = []
    dev_all = []
    for name, pcs in built:
        path, spans = assemble(pcs, cfg, nature, warnings, name)
        if signed_area(flatten(path, 0.05)) < 0 and name == "outer":
            pass
        for pc, (s0, s1) in zip(pcs, spans):
            d = piece_deviation(pc, path[s0:s1])
            rec = {"ring": name, "k": pc["k"], "t": pc["t"], "from": np.round(pc["P"], 3).tolist(), "to": np.round(pc["Q"], 3).tolist(),
                   "segs": [s0, s1], "fit": pc.get("fit"), "axis": pc.get("axis"), "edge": source_of(pc["o"])}
            if d is not None and len(d):
                rec["dev"] = {"median": round(float(np.median(d)), 3), "p95": round(float(np.percentile(d, 95)), 3), "max": round(float(d.max()), 3)}
                if pc["t"] not in ("X", "F", "S"):
                    dev_all.append(d)
                if rec["dev"]["p95"] > cfg["accuracy"]["flag_mm"]:
                    rec["flag"] = True
            out["pieces"].append(rec)
        path = round_path(path)
        allpaths.append((name, path))
        if name == "outer":
            out["outer"] = path
        else:
            out["holes"].append({"name": name, "path": path})
    D = np.concatenate(dev_all) if dev_all else np.zeros(1)
    rep = {"deviation_to_evidence_mm": {"median": round(float(np.median(D)), 3), "p95": round(float(np.percentile(D, 95)), 3), "max": round(float(D.max()), 3)},
           "rings": {name: ring_metrics(p, cfg) for name, p in allpaths}, "warnings": warnings, "levels": levels,
           "flagged_pieces": [f"{r['ring']}:{r['k']} ({r['t']}) p95 {r['dev']['p95']} at {r['from']}" for r in out["pieces"] if r.get("flag")]}
    tot_nodes = sum(m["nodes"] for m in rep["rings"].values())
    tot_len = sum(m["length_mm"] for m in rep["rings"].values())
    rep["nodes_per_10mm_all"] = round(tot_nodes / tot_len * 10, 2) if tot_len else 0
    tgt = cfg["nodes"]["nature_max_per_10mm" if nature else "structure_max_per_10mm"]
    rep["nodes_target_max"] = tgt
    inc, exc, touching = region_checks(w, out, J, cfg)
    rep["included_non_object"] = inc
    rep["excluded_object_like"] = exc
    rep["pieces_ending_on_frame"] = touching
    out["report"] = rep
    write_json(w.p("outline.json"), out)
    lines = [f"layer {w.meta['layer']}  style {'nature' if nature else 'structure'}",
             f"deviation of the line from the edge evidence (fitted pieces): {rep['deviation_to_evidence_mm']}  (target median <= {cfg['accuracy']['target_mm']}, flag > {cfg['accuracy']['flag_mm']})",
             f"anchor points per 10 mm (all rings): {rep['nodes_per_10mm_all']}  target at most {tgt} (fewer is fine)"
             + ("  ABOVE TARGET" if rep["nodes_per_10mm_all"] > tgt else "")]
    for name, m in rep["rings"].items():
        lines.append(f"  {name}: nodes {m['nodes']} (lines {m['lines']}, curves {m['curves']}), {m['length_mm']} mm, {m['nodes_per_10mm']}/10mm, right angles {m['right_angles']}, "
                     f"axis-aligned share {m['axis_share']}, simple {m['simple']}, short<{cfg['checks']['min_segment_mm']}mm {len(m['short_segments'])}, reversals {len(m['reversals'])}")
        for s in m["short_segments"]:
            lines.append(f"     short segment {s}")
        for s in m["reversals"]:
            lines.append(f"     reversal {s}")
    for l_ in levels:
        lines.append(f"  level {l_['axis']}={l_['value']}" + (f" \"{l_['name']}\"" if l_.get("name") else "")
                     + f" for {len(l_['pieces'])} lines (spread before {l_['spread_before_mm']} mm)")
    for f in rep["flagged_pieces"]:
        lines.append(f"  FLAG {f}")
    for wmsg in warnings:
        lines.append(f"  WARN {wmsg}")
    # biggest first; solid faces summed up in one line (usually the object itself)
    inc_s = sorted(inc, key=lambda r_: -r_["area_mm2"])
    solid = [r_ for r_ in inc_s if r_["cause"] == "solid" and not r_["in_ignored_box"]]
    if solid:
        lines.append(f"  CHECK included   {len(solid)} solid-face place(s), biggest first: "
                     + "; ".join(f"{r_['area_mm2']} mm2 at {r_['at']}" for r_ in solid)
                     + " - copied-band colour, but the same flat colour goes on further in (roof, bush, dark water, plain stone): "
                       "leave them if the picture shows the face there")
    for r_ in inc_s:
        if r_ in solid:
            continue
        tag = "in an ignored box" if r_["in_ignored_box"] else "NOT in any ignored box"
        why = {"transparent": "transparent inside the line - a concavity jumped over?",
               "band": "copied band / streaks inside the line - a smear taken in?",
               "solid": "copied-band colour, but the same flat colour goes on further in (a solid face such as a roof, "
                        "bush or dark water reads as 'copied') - usually the object: leave it if the picture shows the face"}[r_["cause"]]
        lines.append(f"  CHECK included   {r_['thickness_mm']} mm thick at {r_['at']} box {r_['box']} ({tag}, {r_['cause']}): {why}")
    for r_ in sorted(exc, key=lambda r_: -r_["area_mm2"]):
        tag = "in an ignored box" if r_["in_ignored_box"] else "NOT in any ignored box"
        lines.append(f"  CHECK excluded   {r_['thickness_mm']} mm thick at {r_['at']} box {r_['box']} ({tag}): opaque, not band, left outside the line"
                     " - part of the object cut off?")
    for r_ in touching:
        lines.append(f"  CHECK frame end  {r_['ring']}:{r_['k']} ({r_['t']}) {r_['from']} -> {r_['to']} ends on the {r_['frame']} frame line"
                     " - is this the right place for the object next to the frame to meet the frame?")
    (w.dir / "check").mkdir(exist_ok=True)
    w.p("check/report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    draw_check(w, out, ev, cfg, tiles=not a.no_tiles, regions=inc + exc)


def region_checks(w, out, J, cfg):
    """Rule 1, 2 and the 'keep concave places' check, done on the picture grid:
      included  inside the line but transparent, or a copied band, or streaks (colour stretched outward):
                a concavity jumped over, or a smear taken in
      excluded  outside the line but opaque and neither copied band nor streaks: a part of the object
                that may have been cut off (a softly shaded face), unless it is a blob or band left out on
                purpose (then it should lie in an "ignored" box)
    Only parts thicker than checks.region_min_mm (both directions) are reported.
    Also lists non-frame pieces that end on a frame line (how an object next to the frame is closed)."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    ppm = w.ppm
    rgba = w.art_rgba()
    Hp, Wp = rgba.shape[:2]
    inside = rgba[..., 3] > 127
    band = np.asarray(Image.open(w.p("band_mask.png"))) > 0 if w.p("band_mask.png").exists() else np.zeros_like(inside)
    streak = np.asarray(Image.open(w.p("streak_mask.png"))) > 0 if w.p("streak_mask.png").exists() else np.zeros_like(inside)
    img = Image.new("L", (Wp, Hp), 0)
    d = ImageDraw.Draw(img)
    d.polygon([tuple(q * ppm) for q in flatten(out["outer"], 0.05)], fill=255)
    for h in out["holes"]:
        d.polygon([tuple(q * ppm) for q in flatten(h["path"], 0.05)], fill=0)
    R = np.asarray(img) > 127
    min_th = cfg["checks"]["region_min_mm"]
    boxes = ignored_boxes(J)
    fl_ = w.meta["frame_lines"]
    rgbf = rgba[..., :3].astype(np.float32)
    solid_ring = max(2, int(round(0.4 * ppm)))

    def cause_of(comp_full):
        """For a part taken inside the line: transparent, copied band / streaks, or a solid face (the
        band colour simply goes on further inward, so the band finder could not tell it from a copy)."""
        if (~inside[comp_full]).mean() > 0.3:
            return "transparent"
        grown = ndi.binary_dilation(comp_full, iterations=solid_ring)
        beyond = grown & ~comp_full & R & inside & ~band & ~streak
        if beyond.sum() < 0.3 * comp_full.sum() or beyond.sum() < 20:
            return "band"
        c_in = np.median(rgbf[comp_full], axis=0)
        c_on = np.median(rgbf[beyond], axis=0)
        sd_on = rgbf[beyond].std(axis=0).max()
        return "solid" if np.abs(c_in - c_on).max() < 14 and sd_on < 14 else "band"

    def comps(mask, kind):
        dist = ndi.distance_transform_edt(mask)
        lab, n = ndi.label(mask)
        res = []
        if n == 0:
            return res
        mx = ndi.maximum(dist, lab, index=np.arange(1, n + 1))
        sl = ndi.find_objects(lab)
        for k in range(n):
            th = 2 * mx[k] / ppm
            if th < min_th:
                continue
            ys, xs = sl[k]
            bx = [round(xs.start / ppm, 2), round(ys.start / ppm, 2), round(xs.stop / ppm, 2), round(ys.stop / ppm, 2)]
            cy, cx = ndi.center_of_mass(lab[sl[k]] == k + 1)
            at = [round(float(xs.start + cx + 0.5) / ppm, 2), round(float(ys.start + cy + 0.5) / ppm, 2)]
            comp = lab[sl[k]] == k + 1
            if boxes:
                cyy, cxx = np.nonzero(comp)
                px_ = (xs.start + cxx + 0.5) / ppm
                py_ = (ys.start + cyy + 0.5) / ppm
                inb = np.zeros(len(px_), bool)
                for b in boxes:
                    inb |= (px_ >= b[0] - 0.05) & (px_ <= b[2] + 0.05) & (py_ >= b[1] - 0.05) & (py_ <= b[3] + 0.05)
                in_ign = inb.mean() >= 0.9                     # mostly inside the boxes given as intended
            else:
                in_ign = False
            rec = {"kind": kind, "at": at, "box": bx, "thickness_mm": round(th, 2), "area_mm2": round(float((lab[sl[k]] == k + 1).sum()) / ppm ** 2, 2),
                   "in_ignored_box": bool(in_ign)}
            if kind == "included":
                full = np.zeros_like(mask)
                full[sl[k]] = comp
                rec["cause"] = cause_of(full)
            res.append(rec)
        return res

    # only near the line (where bands and smears sit), never in the frame bleed (included there on purpose)
    zone = cfg["checks"]["region_zone_mm"] * ppm
    d_in = ndi.distance_transform_edt(R)
    d_out = ndi.distance_transform_edt(~R)
    near_line = (d_in < zone) & (d_out < zone) | (R & (d_in < zone)) | (~R & (d_out < zone))
    yy, xx = np.mgrid[0:Hp, 0:Wp]
    xmm, ymm = (xx + 0.5) / ppm, (yy + 0.5) / ppm
    near_frame = np.zeros_like(inside)
    for side, arr in (("left", xmm), ("right", xmm), ("bottom", ymm), ("top", ymm)):
        if fl_.get(side) is not None:
            near_frame |= np.abs(arr - fl_[side]) < cfg["checks"]["frame_zone_mm"]
    d_edge = ndi.distance_transform_edt(inside)
    smear = streak & (d_edge < cfg["checks"]["smear_edge_mm"] * ppm)
    keep = near_line & ~near_frame
    inc = comps(R & (~inside | band | smear) & keep, "included")
    exc = comps(~R & inside & ~band & ~smear & keep, "excluded")
    fl = w.meta["frame_lines"]
    touching = []
    for r_ in out["pieces"]:
        if r_["t"] == "F":
            continue
        for end in (r_["from"], r_["to"]):
            for side, k in (("left", 0), ("right", 0), ("bottom", 1), ("top", 1)):
                if fl.get(side) is not None and abs(end[k] - fl[side]) < 0.05:
                    touching.append({"ring": r_["ring"], "k": r_["k"], "t": r_["t"], "from": r_["from"], "to": r_["to"], "frame": side})
    return inc, exc, touching


def draw_check(w, out, ev, cfg, tiles=True, regions=()):
    rgba = w.art_rgba()
    ppm = w.ppm
    Wmm, Hmm = w.meta["art_mm"]
    cdir = w.p("check")
    (cdir / "tiles").mkdir(parents=True, exist_ok=True)
    for f in (cdir / "tiles").glob("*.png"):
        f.unlink()
    flags = [r for r in out["pieces"] if r.get("flag")]

    def deco(v, nodes=True):
        for c in ev.ev["alpha"]:
            v.poly(c["pts"], (0, 170, 255, 200), w=1)
        for c in ev.ev["evidence"]:
            v.poly(c["pts"], (255, 140, 0, 170), w=1)
        v.path(out["outer"], (0, 160, 70, 255), w=2, nodes=nodes)
        for h in out["holes"]:
            v.path(h["path"], (0, 160, 70, 255), w=2, nodes=nodes)
        from PIL import ImageDraw
        d = ImageDraw.Draw(v.cv)
        for r in flags:
            p = np.array(r["from"]) * 0.5 + np.array(r["to"]) * 0.5
            a = v.T(p)
            d.ellipse([a[0] - 14, a[1] - 14, a[0] + 14, a[1] + 14], outline=(230, 0, 0, 255), width=3)
        for r in regions:                       # CHECK places: red = taken in, orange = left out (dashed if in an ignored box)
            col = (230, 0, 0, 255) if r["kind"] == "included" else (255, 140, 0, 255)
            a, b = v.T(r["box"][:2]), v.T(r["box"][2:])
            if r.get("in_ignored_box"):
                for xx in range(int(a[0]), int(b[0]), 10):
                    d.line([(xx, a[1]), (min(xx + 5, b[0]), a[1])], fill=col, width=2)
                    d.line([(xx, b[1]), (min(xx + 5, b[0]), b[1])], fill=col, width=2)
            else:
                d.rectangle([a[0], a[1], b[0], b[1]], outline=col, width=3)

    s_over = min(1600 / Wmm, 1100 / Hmm)
    v = View(rgba, ppm, -1, -1, Wmm + 1, Hmm + 1, s_over)
    deco(v, nodes=False)
    v.save(cdir / "overview.png")
    index = []
    if tiles:
        from shapely.geometry import LineString, box
        s = cfg["views"]["check_px_per_mm"]
        tw, th = cfg["views"]["tile_mm"]
        lines = [LineString(flatten(out["outer"], 0.1))] + [LineString(flatten(h["path"], 0.1)) for h in out["holes"]]
        for k, (x0, y0, x1, y1) in enumerate(tiles_along((-0.8, -0.8, Wmm + 0.8, Hmm + 0.8), (tw, th), overlap=1.0)):
            bx = box(x0, y0, x1, y1)
            if not any(l_.intersects(bx) for l_ in lines):
                continue
            v = View(rgba, ppm, x0, y0, x1, y1, s)
            deco(v)
            fl_list = [f"FLAG {r['ring']}:{r['k']} ({r['t']}) p95 {r['dev']['p95']} mm" for r in flags
                       if bx.contains(LineString([r["from"], r["to"]]).centroid)]
            fl_list += [f"CHECK {r['kind']} {r['thickness_mm']} mm at {r['at']}" + (f" ({r['cause']})" if r.get("cause") else "")
                        for r in regions if not r.get("in_ignored_box") and bx.intersects(box(*r["box"]))]
            name = f"tile_{k:03d}_x{x0:g}_y{y0:g}.png"
            v.save(cdir / "tiles" / name)
            index.append({"file": f"check/tiles/{name}", "window_mm": [x0, y0, x1, y1], "flags": fl_list, "n_flags": len(fl_list)})
    write_json(cdir / "tiles.json", index)


if __name__ == "__main__":
    main()
