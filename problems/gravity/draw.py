# Draw a gravity pile as SVG: the open box (or cup, with its rim dashed), the pieces, and with --forces each contact force as an arrow from the contact
# point into the piece it pushes (length proportional to the force; a piece weighs 1, drawn as 0.1).
#   python3 problems/gravity/draw.py data/gravity/4-8.json out.svg [--forces]
import json, math, sys

COLOR = {3: "#d0553f", 4: "#3f9b6b", 5: "#8a5cc2", 6: "#d39a2c", 7: "#c2477e", 8: "#2f8f9d"}


def verts(k, x, y, t):
    r = 0.5 / math.cos(math.pi / k)  # inradius 0.5
    return [(x + r * math.cos(t + math.pi / 2 + 2 * math.pi * j / k), y + r * math.sin(t + math.pi / 2 + 2 * math.pi * j / k)) for j in range(k)]


def svg(d, forces=False, px=720):
    W = d.get("width", 2.5); H = max(W if d.get("cup") else d["score"], 0.5)
    pad = 0.125
    s = px / (W + 2 * pad)
    T = lambda x, y: (round((x + pad) * s, 2), round((H + pad - y) * s, 2))
    h = round((H + 2 * pad) * s)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {h}" width="{px}" height="{h}"><rect width="100%" height="100%" fill="#fff"/>']
    box = " ".join(f"{a},{b}" for a, b in (T(0, H + pad * 0.8), T(0, 0), T(W, 0), T(W, H + pad * 0.8)))
    out.append(f'<polyline points="{box}" fill="none" stroke="#222" stroke-width="2"/>')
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
