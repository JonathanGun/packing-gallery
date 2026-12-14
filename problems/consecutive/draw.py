# Draw a packing of triangles of sides 1..n in a triangle as SVG, each piece shaded by its size.
#   python3 problems/consecutive/draw.py data/consecutive/tri-8.json out.svg
import json, math, sys


def tri(s, x, y, t):
    r = s / math.sqrt(3)
    return [(x + r * math.cos(t + math.pi / 2 + 2 * math.pi * j / 3), y + r * math.sin(t + math.pi / 2 + 2 * math.pi * j / 3)) for j in range(3)]


def svg(d, px=480):
    S, n = d["container"]["size"], d["n"]
    s, mid = px / (1.08 * S), S / (4 * math.sqrt(3))  # mid: halfway between the container's base and apex
    T = lambda x, y: (round(px / 2 + x * s, 2), round(px / 2 - (y - mid) * s, 2))
    pts = lambda P: " ".join(f"{a},{b}" for a, b in (T(*v) for v in P))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {px}" width="{px}" height="{px}"><rect width="100%" height="100%" fill="#fff"/>',
           f'<polygon points="{pts(tri(S, 0, 0, 0))}" fill="#f4f4f4" stroke="#222" stroke-width="1.6"/>']
    for side, x, y, t in d["pieces"]:
        light = 70 - 40 * (side - 1) / max(n - 1, 1)  # small pieces light, large dark
        out.append(f'<polygon points="{pts(tri(side, x, y, t))}" fill="hsl(9,60%,{light:.0f}%)" stroke="#fff" stroke-width="1.2"/>')
    return "".join(out) + "</svg>"


if __name__ == "__main__":
    open(sys.argv[2], "w").write(svg(json.loads(open(sys.argv[1]).read())))
