#!/usr/bin/env python3
"""
soundhole_template.py — generates 3D-printable SVG and DXF templates for a soundhole.

Produces four files:
  soundhole_template.svg / .dxf         — solid soundhole shape
  soundhole_template_inverse.svg / .dxf — filled rectangle with soundhole cut out,
                                          rotated to minimise bounding box, 20mm padding

Usage:  python3 soundhole_template.py
"""

import math
import numpy as np
import ezdxf
import trimesh
from matplotlib.text import TextPath
from matplotlib.font_manager import FontProperties
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely import affinity

# ── PARAMETERS ────────────────────────────────────────────────────────────────

MEASURED_LENGTH_MM = None   # None = Inkscape 96 DPI (~62.84 mm)
FONT_PATH = "/Users/paul/repos/stencillator/src/assets/Marsh-Regular.otf"

FILL        = "#000000"
LABEL_COLOR = "#ffffff"
BACKGROUND  = "#ffffff"
PADDING_MM  = 12.0    # positive template margin
INV_PADDING_MM = 20.0 # inverse template padding
LABEL_FILL  = 0.42    # label size as fraction of circle diameter (positive template)
BEZIER_STEPS = 64
TEMPLATE_THICKNESS_MM = 0.8   # STL extrusion depth

# ── RAW GEOMETRY ──────────────────────────────────────────────────────────────

T_CX, T_CY, T_R = 232.51152, 218.52249, 19.72291
B_CX, B_CY, B_R = 167.41721, 414.14105, 22.165648

P2_START = (166.518,          436.26958)
P2_CP1   = (166.518 + 75.317,    436.26958 + 0.43094)
P2_CP2   = (166.518 + 138.11341, 436.26958 - 214.7184)
P2_END   = (166.518 + 73.33966,  436.26958 - 236.22852)

P1_START = (178.82082,          413.01445)
P1_CP1   = (178.82082 + 34.45205,  413.01445 - 29.12883)
P1_CP2   = (178.82082 + 81.73083,  413.01445 - 162.35332)
P1_END   = (178.82082 + 62.11766,  413.01445 - 187.92228 + 0.45342)

# ── SCALE ─────────────────────────────────────────────────────────────────────

_RAW_LENGTH = (B_CY + B_R) - (T_CY - T_R)
_SCALE = MEASURED_LENGTH_MM / _RAW_LENGTH if MEASURED_LENGTH_MM else 25.4 / 96

def sc(v):  return v * _SCALE
def fmt(x, y): return f"{sc(x):.4f},{sc(y):.4f}"

# ── GEOMETRY HELPERS ──────────────────────────────────────────────────────────

def cubic_bezier_pts(p0, p1, p2, p3, n=BEZIER_STEPS):
    t = np.linspace(0, 1, n + 1)
    return [((1-ti)**3*p0[0] + 3*(1-ti)**2*ti*p1[0] + 3*(1-ti)*ti**2*p2[0] + ti**3*p3[0],
             (1-ti)**3*p0[1] + 3*(1-ti)**2*ti*p1[1] + 3*(1-ti)*ti**2*p2[1] + ti**3*p3[1])
            for ti in t]

def soundhole_shape():
    """Shapely union of strip + two circles in raw SVG coordinates."""
    p1_pts = cubic_bezier_pts(P1_START, P1_CP1, P1_CP2, P1_END)
    p2_pts = cubic_bezier_pts(P2_START, P2_CP1, P2_CP2, P2_END)
    strip = Polygon(p1_pts + [P2_END] + list(reversed(p2_pts)) + [P1_START])
    t_circle = Point(T_CX, T_CY).buffer(T_R, resolution=BEZIER_STEPS)
    b_circle = Point(B_CX, B_CY).buffer(B_R, resolution=BEZIER_STEPS)
    return unary_union([strip, t_circle, b_circle])

def rotate_pt(px, py, cx, cy, deg):
    """Rotate point (px,py) around (cx,cy) by deg counterclockwise."""
    r = math.radians(deg)
    dx, dy = px - cx, py - cy
    return cx + dx*math.cos(r) - dy*math.sin(r), cy + dx*math.sin(r) + dy*math.cos(r)

def shapely_to_svg_path(geom):
    """Shapely polygon/multipolygon → SVG path d-string (scaled to mm)."""
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    parts = []
    for poly in polys:
        for ring in [poly.exterior] + list(poly.interiors):
            coords = list(ring.coords)
            parts.append(f"M {sc(coords[0][0]):.4f},{sc(coords[0][1]):.4f}")
            for x, y in coords[1:]:
                parts.append(f"L {sc(x):.4f},{sc(y):.4f}")
            parts.append("Z")
    return " ".join(parts)

# ── LETTER GEOMETRY (shared by SVG and STL) ──────────────────────────────────

def letter_shapely_raw(char, cx_raw, cy_raw, target_size_raw):
    """
    Shapely polygon for a character in raw SVG coordinates, centered at
    (cx_raw, cy_raw) with largest dimension = target_size_raw.
    Bezier curves are discretised; inner loops (e.g. counters of B) are holes.
    """
    fp = FontProperties(fname=FONT_PATH)
    tp = TextPath((0, 0), char, size=1, prop=fp)
    bb = tp.get_extents()
    char_cx = (bb.xmin + bb.xmax) / 2
    char_cy = (bb.ymin + bb.ymax) / 2
    scale = target_size_raw / max(bb.width, bb.height)

    def tr(x, y):   # mpl → SVG raw coords (flip Y)
        return cx_raw + (x - char_cx) * scale, cy_raw - (y - char_cy) * scale

    def quad(p0, p1, p2, n=8):
        return [tr((1-t)**2*p0[0]+2*(1-t)*t*p1[0]+t**2*p2[0],
                   (1-t)**2*p0[1]+2*(1-t)*t*p1[1]+t**2*p2[1]) for t in np.linspace(0,1,n+1)[1:]]

    def cubic(p0, p1, p2, p3, n=8):
        return [tr((1-t)**3*p0[0]+3*(1-t)**2*t*p1[0]+3*(1-t)*t**2*p2[0]+t**3*p3[0],
                   (1-t)**3*p0[1]+3*(1-t)**2*t*p1[1]+3*(1-t)*t**2*p2[1]+t**3*p3[1])
                for t in np.linspace(0,1,n+1)[1:]]

    subpaths, cur, last = [], [], (0.0, 0.0)
    for verts, code in tp.iter_segments():
        if code == tp.MOVETO:
            if len(cur) >= 3: subpaths.append(cur)
            cur  = [tr(verts[0], verts[1])]
            last = (verts[0], verts[1])
        elif code == tp.LINETO:
            cur.append(tr(verts[0], verts[1]))
            last = (verts[0], verts[1])
        elif code == tp.CURVE3:
            cp, ep = (verts[0],verts[1]), (verts[2],verts[3])
            cur.extend(quad(last, cp, ep)); last = ep
        elif code == tp.CURVE4:
            cp1,cp2,ep = (verts[0],verts[1]),(verts[2],verts[3]),(verts[4],verts[5])
            cur.extend(cubic(last, cp1, cp2, ep)); last = ep
        elif code == tp.CLOSEPOLY:
            if len(cur) >= 3: subpaths.append(cur)
            cur = []
    if len(cur) >= 3: subpaths.append(cur)

    polys = []
    for pts in subpaths:
        try:
            p = Polygon(pts).buffer(0)
            if p.area > 1e-6: polys.append(p)
        except Exception: pass

    if not polys: return Polygon()

    # Even-odd classification: count how many other polygons contain each one.
    # Even depth (0, 2, …) → outer/filled; odd depth (1, 3, …) → hole.
    outer, holes = [], []
    for i, p in enumerate(polys):
        depth = sum(1 for j, q in enumerate(polys)
                    if i != j and q.contains(p.representative_point()))
        (holes if depth % 2 else outer).append(p)

    result = unary_union(outer)
    if holes:
        result = result.difference(unary_union(holes))
    return result


# ── STENCIL LETTER PATH (SVG) ─────────────────────────────────────────────────

def letter_path(char, cx_mm, cy_mm, target_mm):
    """
    SVG path d-string for char, centered at (cx_mm, cy_mm).
    target_mm: desired height/width of the letter (largest dimension).
    """
    fp = FontProperties(fname=FONT_PATH)
    tp = TextPath((0, 0), char, size=1, prop=fp)
    bb = tp.get_extents()
    char_cx = (bb.xmin + bb.xmax) / 2
    char_cy = (bb.ymin + bb.ymax) / 2
    scale = target_mm / max(bb.width, bb.height)

    parts = []
    for vertices, code in tp.iter_segments():
        def pt(i):
            x = cx_mm + (vertices[i]   - char_cx) * scale
            y = cy_mm - (vertices[i+1] - char_cy) * scale
            return f"{x:.4f},{y:.4f}"
        if   code == tp.MOVETO:    parts.append(f"M {pt(0)}")
        elif code == tp.LINETO:    parts.append(f"L {pt(0)}")
        elif code == tp.CURVE3:    parts.append(f"Q {pt(0)} {pt(2)}")
        elif code == tp.CURVE4:    parts.append(f"C {pt(0)} {pt(2)} {pt(4)}")
        elif code == tp.CLOSEPOLY: parts.append("Z")
    return " ".join(parts)

# ── STRIP PATH (positive template only) ──────────────────────────────────────

def strip_path():
    return "\n    ".join([
        f"M {fmt(*P1_START)}",
        f"C {fmt(*P1_CP1)} {fmt(*P1_CP2)} {fmt(*P1_END)}",
        f"L {fmt(*P2_END)}",
        f"C {fmt(*P2_CP2)} {fmt(*P2_CP1)} {fmt(*P2_START)}",
        "Z",
    ])

def bounds():
    raw_xs = [T_CX-T_R, T_CX+T_R, B_CX-B_R, B_CX+B_R,
              P1_CP1[0], P1_CP2[0], P1_START[0], P1_END[0],
              P2_CP1[0], P2_CP2[0], P2_START[0], P2_END[0]]
    raw_ys = [T_CY-T_R, T_CY+T_R, B_CY-B_R, B_CY+B_R,
              P1_CP1[1], P1_CP2[1], P1_START[1], P1_END[1],
              P2_CP1[1], P2_CP2[1], P2_START[1], P2_END[1]]
    return sc(min(raw_xs)), sc(min(raw_ys)), sc(max(raw_xs)), sc(max(raw_ys))

# ── SVG GENERATION ────────────────────────────────────────────────────────────

def generate_positive(vx, vy, vw, vh):
    t_lbl = letter_path("T", sc(T_CX), sc(T_CY), sc(T_R) * 2 * LABEL_FILL)
    b_lbl = letter_path("B", sc(B_CX), sc(B_CY), sc(B_R) * 2 * LABEL_FILL)

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{vw:.2f}mm" height="{vh:.2f}mm"
     viewBox="{vx:.4f} {vy:.4f} {vw:.4f} {vh:.4f}">
  <rect x="{vx:.4f}" y="{vy:.4f}" width="{vw:.4f}" height="{vh:.4f}" fill="{BACKGROUND}"/>
  <path fill="{FILL}" d="
    {strip_path()}"/>
  <circle cx="{sc(T_CX):.4f}" cy="{sc(T_CY):.4f}" r="{sc(T_R):.4f}" fill="{FILL}"/>
  <circle cx="{sc(B_CX):.4f}" cy="{sc(B_CY):.4f}" r="{sc(B_R):.4f}" fill="{FILL}"/>
  <path fill="{LABEL_COLOR}" fill-rule="evenodd" d="{t_lbl}"/>
  <path fill="{LABEL_COLOR}" fill-rule="evenodd" d="{b_lbl}"/>
</svg>
"""
    with open("soundhole_template.svg", "w") as f: f.write(svg)
    print("Written: soundhole_template.svg")


def generate_inverse():
    # Rotation angle to make T directly above B (minimises width).
    # Negative: clockwise in math coords = correct visual rotation in SVG y-down space.
    rot_angle = -math.degrees(math.atan2(T_CX - B_CX, B_CY - T_CY))
    rot_cx = (T_CX + B_CX) / 2
    rot_cy = (T_CY + B_CY) / 2

    # Rotate soundhole shape
    hole = soundhole_shape()
    rotated_hole = affinity.rotate(hole, rot_angle, origin=(rot_cx, rot_cy))

    # Bounding box of rotated shape → rectangle with 20mm padding
    pad_raw = INV_PADDING_MM / _SCALE
    minx, miny, maxx, maxy = rotated_hole.bounds
    rx0, ry0 = minx - pad_raw, miny - pad_raw
    rx1, ry1 = maxx + pad_raw, maxy + pad_raw

    rect = Polygon([(rx0,ry0),(rx1,ry0),(rx1,ry1),(rx0,ry1)])
    template = rect.difference(rotated_hole)
    template_path = shapely_to_svg_path(template)

    # Rotated circle centres (in mm)
    rT_cx, rT_cy = rotate_pt(T_CX, T_CY, rot_cx, rot_cy, rot_angle)
    rB_cx, rB_cy = rotate_pt(B_CX, B_CY, rot_cx, rot_cy, rot_angle)
    rT_cx_mm, rT_cy_mm = sc(rT_cx), sc(rT_cy)
    rB_cx_mm, rB_cy_mm = sc(rB_cx), sc(rB_cy)
    tR_mm, bR_mm = sc(T_R), sc(B_R)

    # Label size — same as circle diameter so they're readable in the solid
    t_size = tR_mm * 2 * LABEL_FILL
    b_size = bR_mm * 2 * LABEL_FILL

    # Place labels in the solid beside each circle (to the left, away from the strip)
    t_lbl = letter_path("T", rT_cx_mm - tR_mm * 1.8, rT_cy_mm, t_size)
    b_lbl = letter_path("B", rB_cx_mm - bR_mm * 1.8, rB_cy_mm, b_size)

    vx, vy = sc(rx0), sc(ry0)
    vw, vh = sc(rx1 - rx0), sc(ry1 - ry0)

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="{vw:.2f}mm" height="{vh:.2f}mm"
     viewBox="{vx:.4f} {vy:.4f} {vw:.4f} {vh:.4f}">
  <rect x="{vx:.4f}" y="{vy:.4f}" width="{vw:.4f}" height="{vh:.4f}" fill="{BACKGROUND}"/>
  <!-- rectangle minus soundhole (shapely difference, fill-rule evenodd) -->
  <path fill="{FILL}" fill-rule="evenodd" d="{template_path}"/>
  <!-- labels in solid next to circles -->
  <path fill="{LABEL_COLOR}" fill-rule="evenodd" d="{t_lbl}"/>
  <path fill="{LABEL_COLOR}" fill-rule="evenodd" d="{b_lbl}"/>
</svg>
"""
    with open("soundhole_template_inverse.svg", "w") as f: f.write(svg)
    print(f"Written: soundhole_template_inverse.svg  ({vw:.1f} x {vh:.1f} mm, rotated {rot_angle:.1f}°)")


# ── DXF GENERATION ───────────────────────────────────────────────────────────

def dxf_pts(shapely_ring):
    """Extract (x, y_flipped) mm points from a shapely ring for DXF (Y-up)."""
    return [(sc(x), -sc(y)) for x, y in shapely_ring.coords]

def generate_positive_dxf():
    """Single closed polyline of the soundhole shape."""
    shape = soundhole_shape()
    # Use the exterior of the unioned shape (already the correct outline)
    pts = dxf_pts(shape.exterior)

    doc = ezdxf.new(units=4)  # 4 = millimetres
    msp = doc.modelspace()
    msp.add_lwpolyline(pts, dxfattribs={"closed": True, "layer": "soundhole"})

    doc.saveas("soundhole_template.dxf")
    print("Written: soundhole_template.dxf")


def generate_inverse_dxf():
    """Two closed polylines: outer rectangle + soundhole hole (separate loops)."""
    rot_angle = -math.degrees(math.atan2(T_CX - B_CX, B_CY - T_CY))
    rot_cx = (T_CX + B_CX) / 2
    rot_cy = (T_CY + B_CY) / 2

    hole = soundhole_shape()
    rotated_hole = affinity.rotate(hole, rot_angle, origin=(rot_cx, rot_cy))

    pad_raw = INV_PADDING_MM / _SCALE
    minx, miny, maxx, maxy = rotated_hole.bounds
    rx0, ry0 = minx - pad_raw, miny - pad_raw
    rx1, ry1 = maxx + pad_raw, maxy + pad_raw

    # Rectangle corners (Y-flipped for DXF)
    rect_pts = [
        (sc(rx0), -sc(ry0)), (sc(rx1), -sc(ry0)),
        (sc(rx1), -sc(ry1)), (sc(rx0), -sc(ry1)),
    ]
    hole_pts = dxf_pts(rotated_hole.exterior)

    doc = ezdxf.new(units=4)
    msp = doc.modelspace()
    # Outer rectangle on one layer, soundhole hole on another —
    # slicers treat two closed loops as wall + hole automatically.
    msp.add_lwpolyline(rect_pts,  dxfattribs={"closed": True, "layer": "outline"})
    msp.add_lwpolyline(hole_pts,  dxfattribs={"closed": True, "layer": "cutout"})

    doc.saveas("soundhole_template_inverse.dxf")
    print(f"Written: soundhole_template_inverse.dxf")


# ── STL GENERATION ───────────────────────────────────────────────────────────

def shape_to_mm(geom):
    """Scale shapely geometry to mm and flip Y (SVG→standard Y-up for 3D)."""
    return affinity.scale(geom, xfact=_SCALE, yfact=-_SCALE, origin=(0, 0))

def extrude_to_stl(geom_mm, path):
    mesh = trimesh.creation.extrude_polygon(geom_mm, height=TEMPLATE_THICKNESS_MM)
    mesh.export(path)
    print(f"Written: {path}")

def generate_positive_stl():
    shape = soundhole_shape()
    t_ltr = letter_shapely_raw("T", T_CX, T_CY, T_R * 2 * LABEL_FILL)
    b_ltr = letter_shapely_raw("B", B_CX, B_CY, B_R * 2 * LABEL_FILL)
    shape = shape.difference(unary_union([t_ltr, b_ltr]))
    extrude_to_stl(shape_to_mm(shape), "soundhole_template.stl")


def generate_inverse_stl():
    rot_angle = -math.degrees(math.atan2(T_CX - B_CX, B_CY - T_CY))
    rot_cx = (T_CX + B_CX) / 2
    rot_cy = (T_CY + B_CY) / 2

    hole = soundhole_shape()
    rotated_hole = affinity.rotate(hole, rot_angle, origin=(rot_cx, rot_cy))

    pad_raw = INV_PADDING_MM / _SCALE
    minx, miny, maxx, maxy = rotated_hole.bounds
    rx0, ry0, rx1, ry1 = minx-pad_raw, miny-pad_raw, maxx+pad_raw, maxy+pad_raw
    rect = Polygon([(rx0,ry0),(rx1,ry0),(rx1,ry1),(rx0,ry1)])

    # Letter positions: beside circles in solid (rotated coords)
    rT_cx, rT_cy = rotate_pt(T_CX, T_CY, rot_cx, rot_cy, rot_angle)
    rB_cx, rB_cy = rotate_pt(B_CX, B_CY, rot_cx, rot_cy, rot_angle)
    t_ltr = letter_shapely_raw("T", rT_cx - T_R * 1.8, rT_cy, T_R * 2 * LABEL_FILL)
    b_ltr = letter_shapely_raw("B", rB_cx - B_R * 1.8, rB_cy, B_R * 2 * LABEL_FILL)

    template = rect.difference(rotated_hole).difference(unary_union([t_ltr, b_ltr]))
    extrude_to_stl(shape_to_mm(template), "soundhole_template_inverse.stl")


def generate():
    x0, y0, x1, y1 = bounds()
    p = PADDING_MM
    vx, vy = x0-p, y0-p
    vw, vh = (x1-x0)+2*p, (y1-y0)+2*p

    generate_positive(vx, vy, vw, vh)
    generate_inverse()
    generate_positive_dxf()
    generate_inverse_dxf()
    generate_positive_stl()
    generate_inverse_stl()

    print(f"  Scale: {'measured' if MEASURED_LENGTH_MM else 'Inkscape 96 DPI'} → {_SCALE:.6f} mm/unit")
    print(f"  Soundhole: {sc(_RAW_LENGTH):.2f} mm  T-r={sc(T_R):.2f} mm  B-r={sc(B_R):.2f} mm")
    print(f"  Thickness: {TEMPLATE_THICKNESS_MM} mm")


if __name__ == "__main__":
    generate()
