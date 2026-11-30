"""Step 4. The last step: move the outline 1 mm inward and make plate A and plate B (rules 13-21).

Usage:
  python ct_plates.py WORK_DIR [--judgement judgement.json] [--config FILE]

Reads outline.json and the "objects" / "accept_thin" lists of judgement.json. Writes plates.json:
  A        plate A, thin pieces removed   (rule 17, 20: "지운 선")
  A_thin   plate A, thin pieces kept      (rule 20: "남긴 선")
  B        plate B: objects that would vanish or end thinner than min_width stay on the outline,
           whole and as one object each (rule 17, 18); their base runs straight down until it meets the
           moved line (rule 19; under a tapering spire that is further than 1 mm, at most
           thin.foot_max_reach_mm); everything else is plate A
  list     what vanished in A, what stays thin in A, what B keeps, holes, pieces cut off from the main
           body by the move (A_islands, A_thin_islands, B_islands); widths in mm
  summary  numbers for the report (plate A width must be the product width, rule 14)
Each plate is a list of pieces {"outer": path, "holes": [path]} in art mm.

Mitred offsets keep sharp corners sharp (rule 15). Holes grow by holes.grow_mm into the material
(rule 16). Narrow means: a part of the outline narrower than 2 x inset + min_width (2.7 mm with the
default settings) either vanishes (narrower than 2 x inset) or ends thinner than min_width.
"""
import sys
sys.dont_write_bytecode = True

sys.path.insert(0, __import__("os").path.dirname(__file__))
from ct_common import Work, flatten, geoms, load_config, read_json, round_path, vectorize_ring, write_json  # noqa: E402

import argparse

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


def J(cfg):
    return dict(join_style=2, mitre_limit=cfg["offset"]["mitre_limit"])


def clean(g, min_area):
    """Drop pieces and holes smaller than min_area (slivers left by unions of shifted copies)."""
    if g is None or g.is_empty:
        return Polygon()
    out = []
    for x in geoms(g.buffer(0)):
        if x.area < min_area:
            continue
        holes = [i for i in x.interiors if Polygon(i).area >= min_area]
        out.append(Polygon(x.exterior, holes))
    return unary_union(out) if out else Polygon()


def opened(g, w, cfg):
    if g.is_empty:
        return g
    return g.buffer(-w / 2, **J(cfg)).buffer(w / 2, **J(cfg)).intersection(g)


def width_of(g):
    """Thickness of a part: diameter of the largest circle inside it."""
    lo, hi = 0.0, max(1e-3, max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]))
    for _ in range(16):
        mid = (lo + hi) / 2
        if g.buffer(-mid / 2).is_empty:
            hi = mid
        else:
            lo = mid
    return lo


def ring_of_path(path):
    return Polygon(flatten(path, 0.03)).buffer(0)


def to_paths(g, cfg):
    out = []
    for p in sorted(geoms(g), key=lambda x: -x.area):
        outer = vectorize_ring(np.asarray(p.exterior.coords), line_min_mm=0.12, corner_deg=12.0, curve_tol=0.012,
                               axis_snap_deg=cfg["straight"]["axis_snap_deg"])
        holes = [vectorize_ring(np.asarray(i.coords), line_min_mm=0.12, corner_deg=12.0, curve_tol=0.012,
                                axis_snap_deg=cfg["straight"]["axis_snap_deg"]) for i in p.interiors]
        out.append({"outer": round_path(outer), "holes": [round_path(h) for h in holes if h]})
    return out


def place(g):
    c = g.representative_point()
    x0, y0, x1, y1 = g.bounds
    return {"at": [round(c.x, 2), round(c.y, 2)], "box": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--judgement", default="judgement.json")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    w = Work(a.work)
    O = read_json(w.p("outline.json"))
    Jd = read_json(w.p(a.judgement)) if w.p(a.judgement).exists() else {}
    off = cfg["offset"]["inset_mm"]
    minw = cfg["thin"]["min_width_mm"]
    grow = cfg["holes"]["grow_mm"]
    min_area = cfg["thin"]["min_report_area_mm2"]
    outer = ring_of_path(O["outer"])
    holes = [ring_of_path(h["path"]) for h in O["holes"]]
    R = outer.difference(unary_union(holes)) if holes else outer           # the outline region
    # --- plate A (rule 13-16, 20)
    A_thin = outer.buffer(-off, **J(cfg))
    if holes:
        A_thin = A_thin.difference(unary_union([h.buffer(grow, **J(cfg)) for h in holes]))
    A_thin = clean(A_thin, 0.005)
    A = clean(opened(A_thin, minw, cfg), 0.05)
    thin_parts = [x for x in geoms(A_thin.difference(A)) if x.area >= min_area]
    vanish = [x for x in geoms(R.difference(opened(R, 2 * off, cfg))) if x.area >= min_area]
    vanish = [x for x in vanish if x.difference(A_thin.buffer(off, **J(cfg))).area > 0.6 * x.area]   # gone from A entirely
    # --- plate B (rule 17-19)
    narrow = [x for x in geoms(R.difference(opened(R, 2 * off + minw, cfg))) if x.area >= min_area]
    tip_area = cfg["thin"]["corner_tip_max_area_mm2"]
    tips = [x for x in narrow if x.area < tip_area]           # sharp corner ends, not objects
    narrow = [x for x in narrow if x.area >= tip_area]
    objects = Jd.get("objects", [])
    accepted = [box(*t["box"]) for t in Jd.get("accept_thin", [])]
    need = set()
    unassigned = []
    for g in narrow:
        best, share = None, 0.0
        for i, ob in enumerate(objects):
            s = g.intersection(box(*ob["box"])).area / g.area
            if s > share:
                best, share = i, s
        if best is not None and share > 0.5:
            need.add(best)
        elif not any(g.intersection(b).area > 0.5 * g.area for b in accepted):
            unassigned.append(g)
    groups = {}
    for i, ob in enumerate(objects):
        groups.setdefault(ob.get("group", ob["name"]), []).append(i)
    keep = set()
    for gname, members in groups.items():
        if any(i in need for i in members):                 # rule 18: the same kind, the same way
            keep.update(members)
    kept_geoms = []
    sweeps = []
    rows_kept = []
    for i in sorted(keep):
        ob = objects[i]
        x0, y0, x1, y1 = ob["box"]
        K = R.intersection(box(x0, y0, x1, y1))
        if K.is_empty:
            continue
        kept_geoms.append(K)
        base = ob.get("base", "down")
        # the object's own base: a strip just above the base line (not touching it, so the host
        # structure under the line does not widen the base)
        foot = K.intersection(box(x0, y1 - 0.25, x1, y1 - 0.03)) if base == "down" else K.intersection(box(x0, y0 + 0.03, x1, y0 + 0.25))
        reach0 = off + cfg["thin"]["foot_overlap_mm"]
        sgn = 1.0 if base == "down" else -1.0
        for comp in geoms(foot):                      # the base carried straight down (rule 19)
            # down until it meets the moved line: under a tapering spire that is further than 1 mm
            reach = reach0
            while True:
                moved = affinity.translate(comp, 0.0, sgn * reach)
                sw = unary_union([comp, moved]).convex_hull
                if A.is_empty or sw.intersection(R).intersection(A).area > 0.02 * comp.area + 1e-4 or reach >= cfg["thin"]["foot_max_reach_mm"]:
                    break
                reach += 0.1
            moved = affinity.translate(comp, 0.0, sgn * (reach + (cfg["thin"]["foot_overlap_mm"] if reach > reach0 else 0.0)))
            sweeps.append(unary_union([comp, moved]).convex_hull)
        rows_kept.append({"name": ob["name"], "group": ob.get("group", ob["name"]), **place(K),
                          "width_mm": round(width_of(K), 2), "triggered": i in need})
    bridge = unary_union(kept_geoms + sweeps).buffer(0.002, **J(cfg)).buffer(-0.002, **J(cfg)).intersection(R) if kept_geoms else Polygon()
    B = clean(unary_union([A, bridge]).buffer(0.002, **J(cfg)).buffer(-0.002, **J(cfg)), 0.05)
    b_thin = [x for x in geoms(B.difference(opened(B, minw * 0.98, cfg))) if x.area >= min_area]
    b_thin = [x for x in b_thin if not any(x.intersection(k).area > 0.5 * x.area for k in kept_geoms)]
    b_lost = [x for x in narrow if x.difference(B).area > 0.5 * x.area and not any(x.intersection(b).area > 0.5 * x.area for b in accepted)]
    # --- holes (rule 4, 16)
    hole_rows = [{"name": h["name"], **place(ring_of_path(h["path"])), "narrow_mm": round(width_of(ring_of_path(h["path"])), 2),
                  "grown_by_mm": grow} for h in O["holes"]]
    skipped = [h for h in Jd.get("holes", []) if not h.get("cut", True)]
    # islands: pieces of a plate cut off from its main body by the 1 mm move (a separate small piece of
    # board; it may fall out or need a bridge)

    def islands(g):
        parts = sorted(geoms(g), key=lambda x: -x.area)
        return [{**place(x), "width_mm": round(width_of(x), 2), "area_mm2": round(x.area, 2)} for x in parts[1:] if x.area >= min_area]
    main_parts = len(geoms(R))
    lists = {
        "A_vanished": [{**place(x), "width_mm": round(width_of(x), 2), "area_mm2": round(x.area, 2)} for x in vanish],
        "A_thin_pieces": [{**place(x), "width_mm": round(width_of(x), 2), "area_mm2": round(x.area, 3)} for x in thin_parts],
        "B_kept_objects": rows_kept,
        "corner_tips": [{**place(x), "width_mm": round(width_of(x), 2), "area_mm2": round(x.area, 3)} for x in tips],
        "B_unassigned_narrow_parts": [{**place(x), "width_mm": round(width_of(x), 2)} for x in unassigned],
        "B_lost": [{**place(x), "width_mm": round(width_of(x), 2)} for x in b_lost],
        "B_thin_left": [{**place(x), "width_mm": round(width_of(x), 2)} for x in b_thin],
        "A_islands": islands(A) if len(geoms(A)) > main_parts else [],
        "A_thin_islands": islands(A_thin) if len(geoms(A_thin)) > main_parts else [],
        "B_islands": islands(B) if len(geoms(B)) > main_parts else [],
        "holes_cut": hole_rows,
        "holes_not_cut": [{"name": h.get("name"), "narrow_mm": h.get("narrow_side_mm"), "why": h.get("why", "narrower than min_narrow_side (rule 4)")} for h in skipped],
        "ignored": Jd.get("ignored", []),
        "review": Jd.get("review", []),
    }
    ab = A.bounds if not A.is_empty else (0, 0, 0, 0)
    summary = {
        "A_width_mm": round(ab[2] - ab[0], 3), "A_bounds": [round(v, 3) for v in ab],
        "frame_box": w.meta.get("frame_box"), "A_pieces": len(geoms(A)), "A_thin_pieces": len(geoms(A_thin)), "B_pieces": len(geoms(B)),
        "A_area": round(A.area, 2), "A_thin_area": round(A_thin.area, 2), "B_area": round(B.area, 2), "outline_area": round(R.area, 2),
        "vanished_in_A": len(vanish), "corner_tips": len(tips), "thin_pieces_in_A": len(thin_parts), "kept_in_B": len(rows_kept),
        "B_unassigned": len(unassigned), "B_lost": len(b_lost), "B_thin_left": len(b_thin),
        "A_islands": len(lists["A_islands"]), "B_islands": len(lists["B_islands"]),
    }
    data = {"A": to_paths(A, cfg), "A_thin": to_paths(A_thin, cfg), "B": to_paths(B, cfg), "list": lists, "summary": summary}
    write_json(w.p("plates.json"), data)
    print(f"plate A: width {summary['A_width_mm']} mm, bounds {summary['A_bounds']}, pieces {summary['A_pieces']}")
    print(f"A vanished parts: {len(vanish)}  thin pieces (< {minw} mm): {len(thin_parts)}")
    for r in lists["A_thin_pieces"]:
        print(f"   thin piece at {r['at']} width {r['width_mm']} mm")
    print(f"B kept objects: {[(r['name'], r['width_mm']) for r in rows_kept]}")
    if unassigned:
        print("WARN narrow parts not inside any object (declare an object or accept_thin):")
        for r in lists["B_unassigned_narrow_parts"]:
            print(f"   at {r['at']} box {r['box']} width {r['width_mm']} mm")
    if b_lost:
        print(f"WARN B loses {len(b_lost)} narrow parts: {[r['at'] for r in lists['B_lost']]}")
    if b_thin:
        print(f"WARN B keeps {len(b_thin)} parts thinner than {minw} mm outside kept objects: {[(r['at'], r['width_mm']) for r in lists['B_thin_left']]}")
    for key, nm in (("A_islands", "A"), ("A_thin_islands", "A (thin kept)"), ("B_islands", "B")):
        for r in lists[key]:
            print(f"WARN plate {nm}: a piece at {r['at']} box {r['box']} ({r['area_mm2']} mm2, width {r['width_mm']} mm) is cut off from the main body "
                  "by the move; it becomes a separate small piece (listed). Check whether it should be an object kept in B or left out.")


if __name__ == "__main__":
    main()
