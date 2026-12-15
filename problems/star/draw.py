# Draw a stored star or curved-triangle packing (problems/star, problems/reuleaux) as a square SVG.
#   python3 problems/star/draw.py data/star/triangle-6-12.json out.svg [px]
import json, math, sys
from pathlib import Path

SIDES = {"triangle": 3, "square": 4, "pentagon": 5, "disk": 0}


def outline(C):
    """Container as an SVG path in math coordinates (y up; the caller flips)."""
    if C["shape"] == "star":
        n, R, r = C["n"], C["R"], C["r"]
        pts = [(R if k % 2 == 0 else r, math.pi / 2 + k * math.pi / n) for k in range(2 * n)]
        xy = [(d * math.cos(a), d * math.sin(a)) for d, a in pts]
        return "M" + " L".join(f"{x:.5f},{y:.5f}" for x, y in xy) + " Z", xy
    s, tau = C["s"], C["tau"]
    P = [(s / math.sqrt(3) * math.cos(a), s / math.sqrt(3) * math.sin(a)) for a in (math.pi / 2, 7 * math.pi / 6, 11 * math.pi / 6)]
    seg = (lambda x, y: f" A{s / tau:.5f},{s / tau:.5f} 0 0 1 {x:.5f},{y:.5f}") if tau > 1e-9 else (lambda x, y: f" L{x:.5f},{y:.5f}")
    xy = list(P)  # plus each arc's midpoint, the farthest it bulges
    for k in range(3):
        (ax, ay), (bx, by) = P[k], P[(k + 1) % 3]
        mx, my = (ax + bx) / 2, (ay + by) / 2; h = math.hypot(mx, my)
        sag = 0 if tau < 1e-9 else s / tau - math.sqrt((s / tau) ** 2 - s * s / 4)
        xy.append((mx + sag * mx / h, my + sag * my / h))
    return f"M{P[0][0]:.5f},{P[0][1]:.5f}" + "".join(seg(*P[(k + 1) % 3]) for k in range(3)) + " Z", xy


def svg(d, px=480):
    path, xy = outline(d["container"])
    xs, ys = [x for x, _ in xy], [y for _, y in xy]
    cx, cy = (min(xs) + max(xs)) / 2, -(min(ys) + max(ys)) / 2  # screen y is flipped
    L = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 * 1.04
    n = SIDES[d["piece"]]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{cx - L:.4f} {cy - L:.4f} {2 * L:.4f} {2 * L:.4f}" width="{px}" height="{px}">',
           f'<rect x="{cx - L:.4f}" y="{cy - L:.4f}" width="{2 * L:.4f}" height="{2 * L:.4f}" fill="#fff"/>',
           f'<g transform="scale(1,-1)"><path d="{path}" fill="#f4f4f4" stroke="#111" stroke-width="{L * 0.006:.4f}"/>']
    for x, y, t in d["pieces"]:
        if n == 0: out.append(f'<circle cx="{x:.5f}" cy="{y:.5f}" r="0.5" fill="#d0553f" stroke="#fff" stroke-width="{L * 0.006:.4f}"/>'); continue
        rho = 1 / (2 * math.sin(math.pi / n))
        pts = " ".join(f"{x + rho * math.cos(t + math.pi / 2 + 2 * math.pi * k / n):.5f},{y + rho * math.sin(t + math.pi / 2 + 2 * math.pi * k / n):.5f}" for k in range(n))
        out.append(f'<polygon points="{pts}" fill="#d0553f" stroke="#fff" stroke-width="{L * 0.006:.4f}"/>')
    return "".join(out) + "</g></svg>"


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(svg(json.loads(Path(sys.argv[1]).read_text()), int(sys.argv[3]) if len(sys.argv) > 3 else 480))
