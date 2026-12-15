# Draw a packing of k-gons of sides 0.9^i in a k-gon as SVG, each piece shaded by its size.
#   python3 problems/shrinking/draw.py data/shrinking/4-20.json out.svg
import json, math, sys


def gon(k, R, x, y, t):
    return [(x + R * math.cos(t + math.pi / 2 + 2 * math.pi * j / k), y + R * math.sin(t + math.pi / 2 + 2 * math.pi * j / k)) for j in range(k)]


def svg(d, px=480):
    k, n, S = d["k"], d["n"], d["container"]["size"]
    R = S / (2 * math.sin(math.pi / k))
    C = gon(k, R, 0, 0, math.pi / k - math.pi)  # corners at -pi/2 +- pi/k: flat base
    ys = [y for _, y in C]
    s, mid = px / (1.08 * max(max(x for x, _ in C) * 2, max(ys) - min(ys))), (max(ys) + min(ys)) / 2
    T = lambda x, y: (round(px / 2 + x * s, 2), round(px / 2 - (y - mid) * s, 2))
    pts = lambda P: " ".join(f"{a},{b}" for a, b in (T(*v) for v in P))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {px}" width="{px}" height="{px}"><rect width="100%" height="100%" fill="#fff"/>',
           f'<polygon points="{pts(C)}" fill="#f4f4f4" stroke="#222" stroke-width="1.6"/>']
    for i, (_, x, y, t) in enumerate(d["pieces"]):
        light = 30 + 40 * i / max(n - 1, 1)  # big pieces dark, small light
        out.append(f'<polygon points="{pts(gon(k, 0.9 ** i / (2 * math.sin(math.pi / k)), x, y, t))}" fill="hsl(150,40%,{light:.0f}%)" stroke="#fff" stroke-width="1"/>')
    return "".join(out) + "</svg>"


if __name__ == "__main__":
    open(sys.argv[2], "w").write(svg(json.loads(open(sys.argv[1]).read())))
