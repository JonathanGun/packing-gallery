# Tiling constructions for the Klein bottle and Moebius strip: triangles, squares and hexagons tile the plane, so lay the
# tiling over the L x L cell (tilted by phi, shifted by an offset), keep the tiles whose centre is in the cell, drop greedily
# the ones that clash with a glued copy, and record for each n the smallest L that still holds n. Candidates are written
# where they beat the record (unverified); the checker and a warm solver run follow.
#   uv run -q --with shapely --with numpy python3 problems/surfaces/construct.py SURFACE N
import json, math, sys
from datetime import date
from pathlib import Path
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon
from geometry import image, offsets, verts

DATA = Path(__file__).resolve().parents[2] / "data"
GROW = 1 + 1e-9  # the tiles touch; grown apart like the torus tilings


def tiles(N, phi):
    """Centres (lattice vectors u, v and the tiles of one lattice cell as (offset, theta)) of the side-1 tiling of N-gons."""
    if N == 4: u, v, cell = (1, 0), (0, 1), [((0, 0), math.pi / 4)]
    elif N == 6: u, v, cell = (math.sqrt(3), 0), (math.sqrt(3) / 2, 1.5), [((0, 0), 0.0)]
    else:  # triangles: an up and a down tile per cell
        h, r = math.sqrt(3) / 2, 1 / (2 * math.sqrt(3))
        u, v, cell = (1, 0), (0.5, h), [((0.5, r), 0.0), ((1.0, h - r), math.pi)]
    c, s = math.cos(phi), math.sin(phi)
    rot = lambda p: (c * p[0] - s * p[1], s * p[0] + c * p[1])
    return rot(u), rot(v), [(rot(o), t + phi) for o, t in cell]


def capacity(surface, N, L, phi, off):
    u, v, cell = tiles(N, phi)
    det = u[0] * v[1] - u[1] * v[0]; k = int(2 * L / min(math.hypot(*u), math.hypot(*v), abs(det) / max(math.hypot(*u), math.hypot(*v)))) + 3
    P = []
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            for o, t in cell:
                x, y = off[0] + i * u[0] + j * v[0] + o[0], off[1] + i * u[1] + j * v[1] + o[1]
                if 0 <= x < L and 0 <= y < L: P.append((x * GROW, y * GROW, t))
    Lg = L * GROW
    if surface in ("mobius", "cylinder"):  # walls: drop tiles poking out
        P = [p for p in P if all(-1e-12 <= q[1] <= Lg + 1e-12 for q in verts(N, *p))]
    polys = [Polygon(verts(N, *p)).buffer(-1e-9) for p in P]
    R = 1 / (2 * math.sin(math.pi / N))
    imgs, owner = [], []
    for a, b in offsets(surface, 2 * R + 0.1, Lg):
        if (a, b) == (0, 0): continue
        for i, p in enumerate(P):
            imgs.append(Polygon(verts(N, *image(surface, Lg, *p, a, b)))); owner.append(i)
    alive = set(range(len(P)))
    tree = STRtree(imgs)
    clash = {i: set() for i in alive}
    for i, g in enumerate(polys):
        for j in tree.query(g, predicate="intersects"): clash[i].add(owner[j]); clash[owner[j]].add(i)
    while True:  # greedy: drop the tile in the most clashes (self-clash counts)
        worst = max(alive, key=lambda i: len(clash[i] & alive) + (i in clash[i]), default=None)
        if worst is None or not (clash[worst] & alive): break
        alive.discard(worst)
    return [P[i] for i in sorted(alive)], Lg


def search(surface, N, nmax=50):
    best = {}
    angles = {0.0, math.pi / 12, math.pi / 6, math.pi / 4} | {math.atan2(b, a) for a in range(1, 6) for b in range(0, a + 1)}
    top = 1.2 * math.sqrt(nmax * N / (4 * math.tan(math.pi / N))) + 1  # side of a cell holding nmax tiles, plus room
    norm = (lambda a, b: a * a + b * b) if N == 4 else (lambda a, b: a * a + a * b + b * b)
    exact = {math.sqrt(norm(a, b)) * (math.sqrt(3) if N == 6 else 1) for a in range(0, 10) for b in range(0, 10) if (a, b) != (0, 0)}
    for L in sorted({round(x, 2) for x in np.arange(1.0, top, 0.02)} | {e for e in exact if e < top} | {e * 2 / math.sqrt(3) for e in exact if e < top}):
        for phi in angles:
            for off in ((0, 0), (0.25, 0.25), (0.5, 0.5), (0.5, 0), (0, 0.5)):
                P, Lg = capacity(surface, N, L, phi, off)
                for n in range(1, min(len(P), nmax) + 1):
                    if n not in best or Lg < best[n][0]: best[n] = (Lg, P[:n])
    return best


if __name__ == "__main__":
    surface, N = sys.argv[1], int(sys.argv[2])
    if True:
        if True:
            for n, (L, P) in sorted(search(surface, N).items()):
                f = DATA / surface / f"{N}-{n}.json"
                cur = json.loads(f.read_text())["score"]
                if L < cur * (1 - 1e-9):
                    f.write_text(json.dumps({"id": f"{surface}/{N}/{n}", "surface": surface, "N": N, "n": n, "score": L, "holder": "Jonathan Gunawan",
                                             "date": date.today().isoformat(), "construction": "tiling", "config": {"poses": [list(p) for p in P]}}))
                    print(surface, N, n, f"{cur:.6f} -> {L:.6f}", flush=True)
