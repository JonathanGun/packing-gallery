# Prove a torus packing with interval arithmetic: no two pieces overlap, across the glued edges too.
#   uv run -q --with mpmath python3 problems/torus/verify.py --check data/torus/*.json
# Records touch to about 1e-13, so the proof is at a slightly larger torus: every lattice vector and every centre is
# scaled by s = L' / L, where L' is L (1 + 1e-9) rounded up at 1e-9. L' is the proven bound printed for each file.
# The torus is square (b1 = (L, 0), b2 = (0, L)) or hexagonal (b1 = (L, 0), b2 = (L / 2, L sqrt 3 / 2)), L = "score".
# For every pair i <= j and every lattice offset v (v != 0 when i = j), with D = s (c_j + v - c_i):
#   - disks (N = 0, diameter 1): |D|^2 >= 1;
#   - polygons: |D| >= 2R (their circumcircles are disjoint), or a direction u and number c with u.w <= c for every
#     vertex w of i and u.w >= c for every vertex of j + D. u is the float normal of one of their edges, c the midpoint
#     of the float gap; both are binary numbers, read exactly.
# Offsets are listed with floats over a range widened by one cell each way; every listed offset is then proven.
# Poses follow PolyPack: vertex k at (x, y) + R (cos a_k, sin a_k), a_k = theta + pi/2 + 2 pi k / N, R = 1 / (2 sin(pi / N)).
# All JSON numbers are binary floats, read exactly; sin, cos, sqrt and pi are enclosed by mpmath.iv at 30 digits.
import json, math, sys
from multiprocessing import Pool
from pathlib import Path
from mpmath import iv, mpf, ceil

iv.dps = 30
STRETCH = 1e-9


def bound(L):
    """L (1 + STRETCH) rounded up at 1e-9, as a float that is at least that."""
    ub = mpf((iv.mpf(L) * (1 + iv.mpf(STRETCH))).b)
    Lp = float(ceil(ub * 10 ** 9) / 10 ** 9)
    return Lp if Lp >= ub else float((ceil(ub * 10 ** 9) + 1) / 10 ** 9)


def float_axis(A, B):
    """Among the edge normals of A and B, the one with the widest gap max(A) <= c <= min(B); returns (gap, ux, uy, c)."""
    best = None
    for P in (A, B):
        for k in range(len(P)):
            ex, ey = P[(k + 1) % len(P)][0] - P[k][0], P[(k + 1) % len(P)][1] - P[k][1]
            h = math.hypot(ex, ey)
            for ux, uy in ((ey / h, -ex / h), (-ey / h, ex / h)):
                hi = max(ux * x + uy * y for x, y in A); lo = min(ux * x + uy * y for x, y in B)
                if best is None or lo - hi > best[0]: best = (lo - hi, ux, uy, (hi + lo) / 2)
    return best


def check(d):
    """Raise unless the packing is proven at the stretched torus; return the proven bound L'."""
    fam, N, P, L, poses = d["family"], d["N"], d["P"], d["score"], d["config"]["poses"]
    assert fam in ("sq", "hex"), f"unknown family {fam}"
    assert N == 0 or N >= 3, f"bad N {N}"
    assert len(poses) == P, f"{len(poses)} poses for P = {P}"
    Lp = bound(L)
    s = iv.mpf(Lp) / iv.mpf(L)
    Li = iv.mpf(L)
    b1 = (Li, iv.mpf(0))
    b2 = (iv.mpf(0), Li) if fam == "sq" else (Li / 2, Li * iv.sqrt(3) / 2)
    f1, f2 = (float(b1[0].mid), float(b1[1].mid)), (float(b2[0].mid), float(b2[1].mid))
    det = f1[0] * f2[1] - f1[1] * f2[0]
    n1, n2 = math.hypot(f2[0], f2[1]) / abs(det), math.hypot(f1[0], f1[1]) / abs(det)  # norms of the dual basis
    if N:
        R = 1 / (2 * iv.sin(iv.pi / N))
        reach2 = (2 * R) ** 2
        offs = [[(R * iv.cos(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * k / N), R * iv.sin(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * k / N))
                 for k in range(N)] for _, _, t in poses]
        foffs = [[(float(x.mid), float(y.mid)) for x, y in o] for o in offs]
        r = 2 * float(R.mid)
    else:
        r = 1.0
    for i in range(P):
        for j in range(i, P):
            dx, dy = poses[j][0] - poses[i][0], poses[j][1] - poses[i][1]
            a0 = (dx * f2[1] - dy * f2[0]) / det; c0 = (f1[0] * dy - f1[1] * dx) / det  # d in lattice coordinates
            for a in range(math.floor(-a0 - r * n1) - 1, math.ceil(-a0 + r * n1) + 2):
                for b in range(math.floor(-c0 - r * n2) - 1, math.ceil(-c0 + r * n2) + 2):
                    if i == j and (a, b) <= (0, 0): continue  # v and -v give the same pair of copies
                    Dx = s * (iv.mpf(poses[j][0]) - iv.mpf(poses[i][0]) + a * b1[0] + b * b2[0])
                    Dy = s * (iv.mpf(poses[j][1]) - iv.mpf(poses[i][1]) + a * b1[1] + b * b2[1])
                    d2 = Dx * Dx + Dy * Dy
                    if N == 0:
                        assert d2.a >= 1, f"disks {i}, {j} + ({a}, {b}) not proven apart"
                        continue
                    if d2.a >= reach2.b: continue
                    fx, fy = float(Dx.mid), float(Dy.mid)
                    gap, ux, uy, c = float_axis(foffs[i], [(x + fx, y + fy) for x, y in foffs[j]])
                    ux, uy, c = iv.mpf(ux), iv.mpf(uy), iv.mpf(c)
                    for wx, wy in offs[i]:
                        assert (ux * wx + uy * wy - c).b <= 0, f"pieces {i}, {j} + ({a}, {b}) not separated (gap {gap:.2e})"
                    for wx, wy in offs[j]:
                        assert (ux * (wx + Dx) + uy * (wy + Dy) - c).a >= 0, f"pieces {i}, {j} + ({a}, {b}) not separated (gap {gap:.2e})"
    return Lp


def run(f):
    try:
        d = json.loads(Path(f).read_text())
        return True, f"ok  {Path(f).name}  L = {d['score']:.12f}  proven at {check(d):.9f}"
    except AssertionError as e:
        return False, f"BAD {Path(f).name}: {e}"


if __name__ == "__main__":
    files = [a for a in sys.argv[1:] if a != "--check"]  # --check for symmetry with problems/mixed/verify.py; this never writes
    with Pool() as pool:
        results = pool.map(run, files, chunksize=4)
    for _, line in results: print(line)
    bad = sum(not ok for ok, _ in results)
    print(f"{len(files) - bad} ok, {bad} bad")
    sys.exit(1 if bad else 0)
