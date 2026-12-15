# Draw a gravity pile as SVG: the open box (or cup, with its rim dashed), the pieces, and with --forces each contact force as an arrow from the contact
# point into the piece it pushes (length proportional to the force; a piece weighs 1, drawn as 0.1). A bowl file is drawn as its
# half disk (rim dashed); a tilt file adds the two tilted gravity directions as arrows above the box, and --forces draws
# its upright forces.
#   python3 problems/gravity/draw.py data/gravity/4-8.json out.svg [--forces]
import json, math, sys

COLOR = {3: "#d0553f", 4: "#3f9b6b", 5: "#8a5cc2", 6: "#d39a2c", 7: "#c2477e", 8: "#2f8f9d"}


def verts(k, x, y, t):
    r = 0.5 / math.cos(math.pi / k)  # inradius 0.5
    return [(x + r * math.cos(t + math.pi / 2 + 2 * math.pi * j / k), y + r * math.sin(t + math.pi / 2 + 2 * math.pi * j / k)) for j in range(k)]


def svg(d, forces=False, px=720):
    R = d["container"]["R"] if d.get("container", {}).get("shape") == "bowl" else None
    W = 2 * R if R else d.get("width", 2.5); H = R if R else max(W if d.get("cup") else d.get("height", d["score"]), 0.5)
    if d.get("tilt") and d.get("tilt_deg"): H += 0.6  # room above the pile for the gravity arrows
    pad = 0.125
    s = px / (W + 2 * pad)
    x0_, y0_ = (-R, -R) if R else (0, 0)  # the drawing's lower left corner in pile coordinates
    T = lambda x, y: (round((x - x0_ + pad) * s, 2), round((H + pad - y + y0_) * s, 2))
    h = round((H + 2 * pad) * s)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {h}" width="{px}" height="{h}"><rect width="100%" height="100%" fill="#fff"/>']
    if R:
        (ax, ay), (bx, _) = T(-R, 0), T(R, 0)
        out.append(f'<path d="M{ax},{ay} A{round(R * s, 2)},{round(R * s, 2)} 0 0 0 {bx},{ay}" fill="none" stroke="#222" stroke-width="2"/>')
        out.append(f'<line x1="{ax}" y1="{ay}" x2="{bx}" y2="{ay}" stroke="#222" stroke-width="1.2" stroke-dasharray="6 5"/>')
    else:
        box = " ".join(f"{a},{b}" for a, b in (T(0, H + pad * 0.8), T(0, 0), T(W, 0), T(W, H + pad * 0.8)))
        out.append(f'<polyline points="{box}" fill="none" stroke="#222" stroke-width="2"/>')
    if d.get("tilt") and d.get("tilt_deg"):
        a = math.radians(d["tilt_deg"]); L = 0.45
        out.append('<defs><marker id="g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0L10,5L0,10z" fill="#999"/></marker></defs>')
        for sx in (-1, 1):
            (gx0, gy0), (gx1, gy1) = T(W / 2, H), T(W / 2 + sx * L * math.sin(a), H - L * math.cos(a))
            out.append(f'<line x1="{gx0}" y1="{gy0}" x2="{gx1}" y2="{gy1}" stroke="#999" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#g)"/>')
    if d.get("cup"):
        (x0, y0), (x1, _) = T(0, W), T(W, W)
        out.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="#222" stroke-width="1.2" stroke-dasharray="6 5"/>')
    for k, x, y, t in d["pieces"]:
        pts = " ".join(f"{a},{b}" for a, b in (T(*v) for v in verts(k, x, y, t)))
        out.append(f'<polygon points="{pts}" fill="{COLOR[k]}" fill-opacity="{.45 if forces else .85}" stroke="#fff" stroke-width="1.2"/>')
    if forces:
        out.append('<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4" markerHeight="4" orient="auto"><path d="M0,0L10,5L0,10z" fill="#111"/></marker></defs>')
        scale = 0.1  # length of a unit force
        for (a, b, px_, py, nx, ny), f in zip(d["contacts"], d["forces"]):
            if f < 1e-6: continue
            L = scale * f
            x0, y0 = T(px_, py); x1, y1 = T(px_ + nx * L, py + ny * L)
            out.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#111" stroke-width="2" marker-end="url(#a)"/>')
    out.append("</svg>")
    return "".join(out)


if __name__ == "__main__":
    open(sys.argv[2], "w").write(svg(json.loads(open(sys.argv[1]).read()), "--forces" in sys.argv))
