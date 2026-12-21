# Snap a stored packing to closed forms and prove the snapped packing in exact arithmetic.
#   uv run -q --with sympy --with mpmath python3 problems/common/verify_exact.py data/star/*.json ...   # snap, prove, store
#   uv run -q --with sympy --with mpmath python3 problems/common/verify_exact.py --check data/*/*.json  # reprove stored ones
#   uv run -q --with sympy --with mpmath python3 problems/common/verify_exact.py --selftest
# 1. Snap. Each free parameter of the record (container size, centres, angles) is matched to a closed form: an angle to a
#    rational multiple of pi (denominator <= 120), any other number to a rational (denominator <= 64), else to
#    (a + b sqrt c)/d, else to (a + b sqrt 2 + e sqrt 3 + f sqrt 6)/d, the simplest first, within SNAP; the container's
#    numbers with smaller coefficients than the pieces' (see snap). The solvers stop about 1e-7 short of touching, so
#    SNAP is 5e-7 relative: looser than the stored decimals, but a snap is only a guess, and step 2 is what counts. When a
#    piece fails step 2, its next few closed forms are tried (other_snaps); failing those it stays a rational next to its
#    floats (a loose piece needs no closed form). The container must snap.
# 2. Prove. The snapped packing is rebuilt with SymPy: every vertex an exact algebraic number. Touching is allowed. Two
#    convex pieces are apart when some edge normal of one has the other entirely on its far side (>=); a disk is apart
#    from a polygon when its centre is outside it at distance >= its radius. Each comparison a <= b is decided by
#    evaluating b - a to 60 digits; when that is within 1e-40 of 0, it must be exactly 0 (its minimal polynomial is x),
#    or it fails. The container comes from a per-category hook below; the score is computed from the snapped container.
# 3. Store. Only when step 2 passes: "exact" (the score, a SymPy string), "exact_config" (the snapped parameters, as
#    strings, keyed as in the record) and "exact_floats" (the score and container fields at full float precision, which
#    build.py shows in place of the rounded-up stored ones). Gravity files are proven for the geometry only: no overlap,
#    inside the box or cup, the height exact. Their balance is the float LP of problems/gravity/verify.py.
import json, math, re, sys
from fractions import Fraction
from pathlib import Path
import sympy as sp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "surfaces"))
from geometry import image, offsets, SURFACES, WALLED

SNAP = float(__import__("os").environ.get("SNAP", 5e-7))  # torus records touch to ~1e-12: SNAP=2e-9 cuts chance fits
MAXLEN = int(__import__("os").environ.get("MAXLEN", 0))  # if set, closed forms longer than this (as SymPy strings) are skipped
X = sp.Symbol("x")


# ---------- snapping ----------
def snaps_angle(t):
    """Rational multiples of pi within SNAP of t, smallest denominator first."""
    t = t % (2 * math.pi)
    for q in range(1, 121):
        p_ = round(t / math.pi * q)
        if abs(p_ * math.pi / q - t) < SNAP and math.gcd(p_, q) == 1: yield sp.pi * sp.Rational(p_, q)


def snap_angle(t):
    t = t % (2 * math.pi)
    q = Fraction(t / math.pi).limit_denominator(120)
    return sp.pi * sp.Rational(q.numerator, q.denominator) if abs(float(q) * math.pi - t) < SNAP else None


def snaps(v, small=False):
    """Closed forms within SNAP of v, simplest first: a / d, then (a + b sqrt c) / d, then
    (a + b sqrt 2 + e sqrt 3 + f sqrt 6) / d, in order of d and then of |b|. Bounds: |b|, d <= 24 (last form: <= 4, d <= 12);
    small (the container, which makes the score): |b|, d <= 12, c in 2, 3, 5, 6 (last form: <= 3, d <= 6), so that a
    chance fit to an irrational value of no closed form is rare (about 1 in 100)."""
    tol = SNAP * max(1, abs(v))
    for d in range(1, 65):
        if abs(round(v * d) - v * d) < tol * d: yield sp.Rational(round(v * d), d)
    B, D, C = (12, 12, (2, 3, 5, 6)) if small else (24, 24, (2, 3, 5, 6, 7, 10, 15))
    for d in range(1, D + 1):
        for b in sorted(range(-B, B + 1), key=abs):
            for c in C:
                a = round(d * v - b * math.sqrt(c))
                if b and abs(a + b * math.sqrt(c) - d * v) < tol * d: yield (a + b * sp.sqrt(c)) / d
    r2, r3, r6 = math.sqrt(2), math.sqrt(3), math.sqrt(6)
    B, D = (3, 6) if small else (4, 12)
    for d in range(1, D + 1):
        for b in range(-B, B + 1):
            for e in range(-B, B + 1):
                for f in range(-B, B + 1):
                    a = round(d * v - b * r2 - e * r3 - f * r6)
                    if abs(a + b * r2 + e * r3 + f * r6 - d * v) < tol * d: yield (a + b * sp.sqrt(2) + e * sp.sqrt(3) + f * sp.sqrt(6)) / d


def snap(v, small=False): return next(snaps(v, small), None)


def torus_L_snaps(L):
    """Torus size: the square root of a closed form of L^2 (sqrt 21, sqrt 12 + 6 sqrt 3, ...), else a small closed form."""
    yield from (sp.sqrt(e) for e in snaps(L * L))
    yield from snaps(L, small=True)


def torus_angle_snaps(t):
    """Torus angle: a rational multiple of pi, else atan of a closed form (a lattice turned to fit), plus pi if needed."""
    yield from snaps_angle(t)
    for w in snaps(math.tan(t)): yield sp.atan(w) + (sp.pi if math.cos(t) < 0 else 0)


def cands(cat, k, v, ang):
    """Closed forms for parameter k of value v, simplest first (at most MAXLEN characters, when set)."""
    if MAXLEN: return (e for e in cands_all(cat, k, v, ang) if len(str(e)) <= MAXLEN)
    return cands_all(cat, k, v, ang)


def cands_all(cat, k, v, ang):
    if cat in ("torus", *SURFACES): return torus_L_snaps(v) if k == "L" else torus_angle_snaps(v) if k in ang else snaps(v)
    return snaps_angle(v) if k in ang else snaps(v, small=not k.startswith("p"))


# ---------- exact comparisons ----------
def sign(e):
    """-1, 0 or 1, proven: 60 digits decide unless within 1e-40 of 0; then 0 only if e is exactly 0."""
    e = sp.sympify(e)
    if e.is_Rational: return int(sp.sign(e))
    v = sp.N(e, 60)
    if abs(v) > 1e-40: return 1 if v > 0 else -1
    try:
        if sp.minimal_polynomial(e, X) == X: return 0
    except Exception: pass  # not algebraic (a turned rattler) or too big: fall through
    if sp.simplify(e) == 0: return 0
    v = sp.N(e, 300)
    if abs(v) > 1e-250: return 1 if v > 0 else -1
    raise ArithmeticError(f"cannot decide the sign of {e}")


def ge(a, b): return sign(sp.sympify(a) - b) >= 0


def fl(e): return float(sp.N(e, 30))


# ---------- pieces ----------
class Poly:
    def __init__(self, V): self.V, self.f = V, [(fl(x), fl(y)) for x, y in V]


class Disk:
    def __init__(self, c, rad): self.c, self.rad, self.f = c, rad, (fl(c[0]), fl(c[1]))


def regular(k, R, x, y, t):
    """Regular k-gon of circumradius R centred at (x, y), vertex angles t + pi/2 + 2 pi j / k (counterclockwise). cos and
    sin of the sum are expanded, so that t = atan(w) (cos t = 1 / sqrt(1 + w^2)) stays algebraic."""
    ct, st = sp.cos(t), sp.sin(t)
    return Poly([(x + R * (ct * sp.cos(a) - st * sp.sin(a)), y + R * (st * sp.cos(a) + ct * sp.sin(a)))
                 for a in (sp.pi / 2 + 2 * sp.pi * j / k for j in range(k))])


def side_R(k): return 1 / (2 * sp.sin(sp.pi / k))  # circumradius of side 1


def normals(P):
    """Outward edge normals (unnormalised) of a counterclockwise polygon, with a point on each edge."""
    V = P.V
    return [((V[(i + 1) % len(V)][1] - V[i][1], V[i][0] - V[(i + 1) % len(V)][0]), V[i]) for i in range(len(V))]


def fnormals(F): return [((F[(i + 1) % len(F)][1] - F[i][1], F[i][0] - F[(i + 1) % len(F)][0]), F[i]) for i in range(len(F))]


def apart_polys(A, B):
    """Some edge normal of A or B has the other polygon on its far side: pick the best axis in floats, prove it exactly."""
    best = None
    for P, Q, which in ((A, B, 0), (B, A, 1)):
        for e, ((nx, ny), (px, py)) in enumerate(fnormals(P.f)):
            L = math.hypot(nx, ny)
            gap = min((nx * (qx - px) + ny * (qy - py)) / L for qx, qy in Q.f)
            if best is None or gap > best[0]: best = (gap, which, e)
    _, which, e = best
    P, Q = (A, B) if which == 0 else (B, A)
    (nx, ny), (px, py) = normals(P)[e]
    return all(ge(nx * (qx - px) + ny * (qy - py), 0) for qx, qy in Q.V)


def dist2_seg(p, a, b):
    """Squared distance from p to segment ab (exact; the foot's place is decided exactly)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy)
    L = dx * dx + dy * dy
    if sign(t) <= 0: return (p[0] - a[0]) ** 2 + (p[1] - a[1]) ** 2
    if sign(t - L) >= 0: return (p[0] - b[0]) ** 2 + (p[1] - b[1]) ** 2
    cr = (p[0] - a[0]) * dy - (p[1] - a[1]) * dx
    return cr * cr / L


def disk_off_poly(D, P):
    """The disk is outside the polygon: its centre is on the far side of an edge, and every edge is >= rad away."""
    out = any(sign(nx * (D.c[0] - px) + ny * (D.c[1] - py)) > 0 for (nx, ny), (px, py) in normals(P))
    if not out: return False
    V = P.V
    near = min(range(len(V)), key=lambda i: fl(dist2_seg(D.c, V[i], V[(i + 1) % len(V)])))  # nearest edge in floats
    return ge(dist2_seg(D.c, V[near], V[(near + 1) % len(V)]), D.rad ** 2)


def apart(A, B):
    if isinstance(A, Disk) and isinstance(B, Disk): return ge((A.c[0] - B.c[0]) ** 2 + (A.c[1] - B.c[1]) ** 2, (A.rad + B.rad) ** 2)
    if isinstance(A, Disk): return disk_off_poly(A, B)
    if isinstance(B, Disk): return disk_off_poly(B, A)
    return apart_polys(A, B)


# ---------- containers ----------
def in_halfplanes(piece, H):
    """Inside every half-plane n.(p - q) <= 0 of H (lists of (n, q))."""
    for (nx, ny), (qx, qy) in H:
        if isinstance(piece, Disk):
            if not ge(-(nx * (piece.c[0] - qx) + ny * (piece.c[1] - qy)), piece.rad * sp.sqrt(nx * nx + ny * ny)): return False
        elif not all(ge(-(nx * (x - qx) + ny * (y - qy)), 0) for x, y in piece.V): return False
    return True


def in_disc(piece, c, R):
    if isinstance(piece, Disk): return ge(R - piece.rad, 0) and ge((R - piece.rad) ** 2, (piece.c[0] - c[0]) ** 2 + (piece.c[1] - c[1]) ** 2)
    return all(ge(R ** 2, (x - c[0]) ** 2 + (y - c[1]) ** 2) for x, y in piece.V)


def outside_disc(piece, R):
    """No point of the piece is within R of the origin (the hole of a ring, the hub of a flower)."""
    O = Disk((0, 0), R)
    if isinstance(piece, Disk): return ge(piece.c[0] ** 2 + piece.c[1] ** 2, (R + piece.rad) ** 2)
    return disk_off_poly(O, piece) if R != 0 else True


def touches_disc(piece, R):
    """The piece reaches the circle of radius R about the origin (its nearest point is at distance exactly R)."""
    V = piece.V
    d2 = [dist2_seg((0, 0), V[i], V[(i + 1) % len(V)]) for i in range(len(V))]
    near = min(d2, key=fl)
    return sign(near - R ** 2) == 0


# ---------- per-category hooks: read the snapped record, return (pieces, inside(piece) -> bool, extra checks, score) ----------
def star_hook(d, S):
    """S: the snapped parameters. Star {n/2}: inside the hull of the tips, apart from each notch triangle (tip, corner, tip)."""
    C = d["container"]; n = C["n"]
    R = S["R"]
    r = S["r"] if C["free"] else R * sp.cos(2 * sp.pi / n) / sp.cos(sp.pi / n)
    T = [(R * sp.cos(sp.pi / 2 + 2 * sp.pi * j / n), R * sp.sin(sp.pi / 2 + 2 * sp.pi * j / n)) for j in range(n)]
    I = [(r * sp.cos(sp.pi / 2 + sp.pi * (2 * j + 1) / n), r * sp.sin(sp.pi / 2 + sp.pi * (2 * j + 1) / n)) for j in range(n)]
    hull = normals(Poly(T))
    notches = [Poly([T[j], T[(j + 1) % n], I[j]]) for j in range(n)]  # counterclockwise, as apart() needs
    def inside(p): return in_halfplanes(p, hull) and all(apart(p, N) for N in notches)
    checks = [("0 < r <= R cos(pi/n)", lambda: sign(r) > 0 and ge(R * sp.cos(sp.pi / n), r))]
    score = n * R * r * sp.sin(sp.pi / n) if C["free"] else R
    return inside, checks, score


def reuleaux_hook(d, S):
    """Curved triangle of chord s, curvature tau = s / rho: inside each of the three discs (or the triangle, tau = 0)."""
    C = d["container"]
    s = S["s"]; tau = S["tau"] if C["free"] else sp.Integer(1)
    P = [(s / sp.sqrt(3) * sp.cos(a), s / sp.sqrt(3) * sp.sin(a)) for a in (sp.pi / 2, 7 * sp.pi / 6, 11 * sp.pi / 6)]
    if tau == 0:
        H = normals(Poly(P))
        inside = lambda p: in_halfplanes(p, H)
        area = sp.sqrt(3) / 4 * s ** 2
    else:
        rho = s / tau
        discs = []
        for k in range(3):
            (ax, ay), (bx, by) = P[k], P[(k + 1) % 3]
            mx, my = (ax + bx) / 2, (ay + by) / 2
            h = sp.sqrt(mx ** 2 + my ** 2)
            back = sp.sqrt(rho ** 2 - s ** 2 / 4)
            discs.append(((mx - back * mx / h, my - back * my / h), rho))
        inside = lambda p: all(in_disc(p, c, R) for c, R in discs)
        th = 2 * sp.asin(tau / 2)
        area = s ** 2 * (sp.sqrt(3) / 4 + 3 * (th - sp.sin(th)) / (2 * tau ** 2))
    checks = [("0 <= tau <= sqrt 3", lambda: sign(tau) >= 0 and ge(sp.sqrt(3), tau))]
    return inside, checks, (area if C["free"] else s)


def curved_pieces(d, S):
    k = {"triangle": 3, "square": 4, "pentagon": 5, "disk": 0}[d["piece"]]
    return [Disk((S[f"p{i}x"], S[f"p{i}y"]), sp.Rational(1, 2)) if k == 0 else regular(k, side_R(k), S[f"p{i}x"], S[f"p{i}y"], S[f"p{i}t"])
            for i in range(d["count"])]


def params(d, cat):
    """The record's free parameters: name -> float, angles marked. Order: container, then pieces."""
    P, ang = {}, set()
    C = d.get("container", {})
    if cat in ("star", "star-free"): P["R"] = C["R"]; P.update({"r": C["r"]} if C["free"] else {})
    elif cat in ("reuleaux", "reuleaux-free"): P["s"] = C["s"]; P.update({"tau": C["tau"]} if C["free"] else {})
    elif cat in ("consecutive", "mixed", "shrinking", "symmetric"): P["S"] = C["size"]
    elif cat == "flowers": P["r"] = d["r"]
    elif cat == "ring": P["r"] = d["r"]; P["R"] = d["R"]
    elif cat == "gravity-cup": P["W"] = d["width"]
    elif cat == "torus":  # a torus turns with its lattice, but shifts freely: piece 0 to the origin; centres in lattice coordinates
        L, poses = d["score"], d["config"]["poses"]; P["L"] = L
        b2 = (0.0, L) if d["family"] == "sq" else (L / 2, L * math.sqrt(3) / 2)
        for i, (x, y, t) in enumerate(poses):
            v = (y - poses[0][1]) / b2[1]; u = (x - poses[0][0] - v * b2[0]) / L
            P[f"p{i}x"], P[f"p{i}y"] = u, v
            if d["N"]: P[f"p{i}t"] = t; ang.add(f"p{i}t")
        return P, ang
    elif cat in SURFACES:  # shift along the free direction (y on the Klein bottle, x on the strips): piece 0 to 0
        poses = d["config"]["poses"]; P["L"] = d["score"]
        dx, dy = (0.0, poses[0][1]) if cat == "klein" else (poses[0][0], 0.0)
        for i, (x, y, t) in enumerate(poses):
            P[f"p{i}x"], P[f"p{i}y"] = x - dx, y - dy
            if d["N"]: P[f"p{i}t"] = t; ang.add(f"p{i}t")
        return P, ang
    a = 0.0  # a round container turns freely: turn the packing so that piece 0 has angle 0 (exact_config is in that frame)
    if cat in ("flowers", "ring") or C.get("shape") == "circle": a = -d["pieces"][0][-1]
    ca, sa = math.cos(a), math.sin(a)
    for i, p in enumerate(d["pieces"]):
        x, y, t = p[-3:]
        x, y, t = ca * x - sa * y, sa * x + ca * y, t + a
        P[f"p{i}x"], P[f"p{i}y"] = x, y
        if not (cat in ("star", "star-free", "reuleaux", "reuleaux-free") and d["piece"] == "disk"):
            P[f"p{i}t"] = t; ang.add(f"p{i}t")
    return P, ang


def flat_polygon(m, Sz):
    """Half-planes (outward normal, point on the edge) of the regular m-gon of side Sz, flat base, centred at the origin."""
    h = Sz / (2 * sp.tan(sp.pi / m))
    return [((sp.cos(b), sp.sin(b)), (h * sp.cos(b), h * sp.sin(b))) for b in (-sp.pi / 2 + 2 * sp.pi * j / m for j in range(m))]


def hook(d, cat, S):
    """(pieces, inside, extra checks, exact score) for the snapped parameters S."""
    if cat in ("star", "star-free"): return (curved_pieces(d, S),) + star_hook(d, S)
    if cat in ("reuleaux", "reuleaux-free"): return (curved_pieces(d, S),) + reuleaux_hook(d, S)
    if cat == "consecutive":  # k-gons of sides 1..n in a polygon of side S (flat base, centred) or a circle of radius S
        Sz, k, shape = S["S"], d.get("k", 3), d["container"]["shape"]
        pieces = [regular(k, p[0] * side_R(k), S[f"p{i}x"], S[f"p{i}y"], S[f"p{i}t"]) for i, p in enumerate(d["pieces"])]
        if shape == "circle": return pieces, (lambda p: in_disc(p, (0, 0), Sz)), [], Sz
        H = flat_polygon({"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6}[shape], Sz)
        return pieces, (lambda p: in_halfplanes(p, H)), [], Sz
    if cat == "shrinking":  # k-gons of sides (9/10)^i in a k-gon of side S with a flat base, centred at the origin
        Sz, k = S["S"], d["k"]
        pieces = [regular(k, sp.Rational(9, 10) ** i * side_R(k), S[f"p{i}x"], S[f"p{i}y"], S[f"p{i}t"]) for i in range(len(d["pieces"]))]
        return pieces, (lambda p: in_halfplanes(p, flat_polygon(k, Sz))), [], Sz
    if cat in ("mixed", "symmetric"):  # symmetric: side-1 pieces in a circle of radius S, scored by its diameter
        Sz, unit = S["S"], d.get("unit", "side")
        pieces = [regular(p[0], 1 if unit == "r1" else side_R(p[0]), S[f"p{i}x"], S[f"p{i}y"], S[f"p{i}t"]) for i, p in enumerate(d["pieces"])]
        if d["container"]["shape"] == "circle": return pieces, (lambda p: in_disc(p, (0, 0), Sz)), [], 2 * Sz if cat == "symmetric" else Sz
        h = Sz / 2
        H = [((1, 0), (h, 0)), ((-1, 0), (-h, 0)), ((0, 1), (0, h)), ((0, -1), (0, -h))]
        return pieces, (lambda p: in_halfplanes(p, H)), [], Sz
    if cat == "flowers":
        r = S["r"]; pieces = [regular(p[0], side_R(p[0]), S[f"p{i}x"], S[f"p{i}y"], S[f"p{i}t"]) for i, p in enumerate(d["pieces"])]
        if d.get("trivial"): return pieces, (lambda p: touches_corner(p)), [], sp.Integer(0)
        return pieces, (lambda p: outside_disc(p, r) and touches_disc(p, r)), [("r >= 0", lambda: sign(r) >= 0)], r
    if cat == "ring":
        r, R = S["r"], S["R"]; pieces = [regular(p[0], side_R(p[0]), S[f"p{i}x"], S[f"p{i}y"], S[f"p{i}t"]) for i, p in enumerate(d["pieces"])]
        return pieces, (lambda p: in_disc(p, (0, 0), R) and outside_disc(p, r)), [("0 <= r <= R", lambda: sign(r) >= 0 and ge(R, r))], sp.pi * (R ** 2 - r ** 2)
    if cat == "torus": return torus_hook(d, S)
    if cat in SURFACES: return surface_hook(d, cat, S)
    if cat in ("gravity", "gravity-cup"):
        pieces = [regular(p[0], 1 / (2 * sp.cos(sp.pi / p[0])), S[f"p{i}x"], S[f"p{i}y"], S[f"p{i}t"]) for i, p in enumerate(d["pieces"])]
        cup = cat == "gravity-cup"
        W = S["W"] if cup else sp.Rational(5, 2)
        top = max((y for P in pieces for _, y in P.V), key=fl)
        H = [((-1, 0), (0, 0)), ((1, 0), (W, 0)), ((0, -1), (0, 0))] + ([((0, 1), (0, W))] if cup else [])
        inside = lambda p: in_halfplanes(p, H)
        if cup: return pieces, inside, [], W
        return pieces, inside, [("top is the highest vertex", lambda: all(ge(top, y) for P in pieces for _, y in P.V))], top
    raise KeyError(cat)


def torus_hook(d, S):
    """Pieces in the cell (x = u b1 + v b2), and a check that every piece is apart from every copy of every piece in the
    neighbouring cells. Pairs whose centres are clearly farther apart than 2R (by 1e-3, in floats) are skipped."""
    N, L = d["N"], S["L"]
    B1, B2 = (L, sp.Integer(0)), ((sp.Integer(0), L) if d["family"] == "sq" else (L / 2, L * sp.sqrt(3) / 2))
    R = side_R(N) if N else sp.Rational(1, 2)
    def make(i, a=0, b=0):
        u, v = S[f"p{i}x"] + a, S[f"p{i}y"] + b
        x, y = u * B1[0] + v * B2[0], u * B1[1] + v * B2[1]
        return regular(N, R, x, y, S[f"p{i}t"]) if N else Disk((x, y), R)
    m = len(d["config"]["poses"]); pieces = [make(i) for i in range(m)]
    f1, f2, fR = (fl(B1[0]), fl(B1[1])), (fl(B2[0]), fl(B2[1])), fl(R)
    k = math.ceil(2 * fR / min(f1[0], abs(f2[1]))) + 1
    def images():
        for i in range(m):
            ci = pieces[i].f if N == 0 else (sum(x for x, _ in pieces[i].f) / N, sum(y for _, y in pieces[i].f) / N)
            for j in range(i, m):
                cj = pieces[j].f if N == 0 else (sum(x for x, _ in pieces[j].f) / N, sum(y for _, y in pieces[j].f) / N)
                for a in range(-k - 1, k + 2):
                    for b in range(-k - 1, k + 2):
                        if (a, b) == (0, 0) or (i == j and (a, b) < (0, 0)): continue
                        dx, dy = cj[0] + a * f1[0] + b * f2[0] - ci[0], cj[1] + a * f1[1] + b * f2[1] - ci[1]
                        if dx * dx + dy * dy > (2 * fR + 1e-3) ** 2: continue
                        assert apart(pieces[i], make(j, a, b)), f"pieces {i} and {j} + ({a}, {b}) overlap"
        return True
    return pieces, (lambda p: True), [("periodic images apart", images)], L


def surface_hook(d, surf, S):
    """Klein bottle, cylinder, Moebius strip (problems/surfaces/geometry.py): every piece apart from every glued copy of
    every piece, and on the strips between the walls y = 0 and y = L. Far pairs (by 1e-3, in floats) are skipped."""
    N, L = d["N"], S["L"]
    R = side_R(N) if N else sp.Rational(1, 2)
    def make(i, a=0, b=0):
        x, y, t = image(surf, L, S[f"p{i}x"], S[f"p{i}y"], S.get(f"p{i}t", sp.Integer(0)), a, b, pi=sp.pi)
        return regular(N, R, x, y, t) if N else Disk((x, y), R)
    m = len(d["config"]["poses"]); pieces = [make(i) for i in range(m)]
    fR, fL = fl(R), fl(L)
    c = [(fl(S[f"p{i}x"]), fl(S[f"p{i}y"])) for i in range(m)]
    def images():
        for i in range(m):
            for j in range(i, m):
                for a, b in offsets(surf, 2 * fR + fL, fL):  # + L: centres were shifted up to L out of the cell
                    if i == j and (a, b) == (0, 0): continue
                    xj, yj, _ = image(surf, fL, c[j][0], c[j][1], 0.0, a, b)
                    if (c[i][0] - xj) ** 2 + (c[i][1] - yj) ** 2 > (2 * fR + 1e-3) ** 2: continue
                    assert apart(pieces[i], make(j, a, b)), f"pieces {i} and {j} + ({a}, {b}) overlap"
        return True
    H = [((0, -1), (0, 0)), ((0, 1), (0, L))]
    inside = (lambda p: in_halfplanes(p, H)) if surf in WALLED else (lambda p: True)
    return pieces, inside, [("glued copies apart", images)], L


def touches_corner(p):
    """Trivial flower (r = 0): the piece has a corner at the origin."""
    return any(sign(x) == 0 and sign(y) == 0 for x, y in p.V)


# ---------- the run ----------
def category(path):
    """The folder, except that a curved or Reuleaux polygon on 3 corners is checked as the curved or Reuleaux triangle it is."""
    cat = Path(path).resolve().parent.name
    if cat in ("curved", "reuleaux-polygons") and json.loads(Path(path).read_text())["container"]["n"] == 3:
        return "reuleaux-free" if cat == "curved" else "reuleaux"
    return cat


def prove(d, cat, S):
    """Raise AssertionError unless the snapped packing holds; return the exact score."""
    pieces, inside, checks, score = hook(d, cat, S)
    for name, ok in checks: assert ok(), name
    for i, p in enumerate(pieces): assert inside(p), f"piece {i} not in the container"
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            assert apart(pieces[i], pieces[j]), f"pieces {i} and {j} overlap"
    s = sp.simplify(score)
    if score.has(sp.asin): return s
    n = sp.nsimplify(s)  # a shorter form only if it is proven equal: nsimplify fits 15 digits and can land on a wrong number
    return n if n == s or sign(n - s) == 0 else s


def exact_floats(d, cat, S, score):
    """The record's numbers recomputed from the closed forms, for the site: score, and the container fields that hold them."""
    out, C = {"score": fl(score)}, {}
    if "container" in d: C["size"] = fl(score / 2 if cat == "symmetric" else score)
    if cat in ("star", "star-free"):
        n = d["container"]["n"]
        C["R"] = fl(S["R"]); C["r"] = fl(S["r"] if d["container"]["free"] else S["R"] * sp.cos(2 * sp.pi / n) / sp.cos(sp.pi / n))
    if cat in ("reuleaux", "reuleaux-free"): C["s"] = fl(S["s"]); C["tau"] = fl(S["tau"]) if d["container"]["free"] else 1.0
    if cat == "ring": out["r"], out["R"] = fl(S["r"]), fl(S["R"])
    if cat == "flowers": out["r"] = fl(S["r"]) if "r" in S else 0.0
    if cat == "gravity-cup": out["width"] = fl(S["W"])
    if C: out["container"] = C
    return out


def snap_record(d, cat):
    """Container parameters must snap (they make the score). A piece parameter that does not snap is kept as a rational
    within 1e-9 of its float: a piece with room to spare (a rattler) has no closed form, and needs none."""
    P, ang = params(d, cat)
    S, loose = {}, []
    for k, v in P.items():
        e = next(cands(cat, k, v, ang), None)
        if e is None and k.startswith("p"):
            q = Fraction(v).limit_denominator(10 ** 9); e = sp.Rational(q.numerator, q.denominator); loose.append(k)
        if e is None: return None, k
        S[k] = e
    return S, loose


def other_snaps(d, cat, S, P, ang, i, per=3):
    """Try the next closed forms (up to per each) for piece i's numbers; keep the first set under which piece i is inside
    and apart from every other piece. True if one fits (S is updated)."""
    import itertools
    keys = [k for k in (f"p{i}x", f"p{i}y", f"p{i}t") if k in S]
    cands_ = [list(itertools.islice(cands(cat, k, P[k], ang), per)) or [S[k]] for k in keys]
    for combo in itertools.product(*cands_):
        T = dict(S, **dict(zip(keys, combo)))
        pieces, inside, _, _ = hook(d, cat, T)
        try:
            if inside(pieces[i]) and all(apart(pieces[i], q) for j, q in enumerate(pieces) if j != i): S.update(T); return True
        except ArithmeticError: pass
    return False


def run(path, store=True):
    """'exact' with the score, 'snap failed at <param>', or 'snapped, proof failed: <why>'."""
    d, cat = json.loads(Path(path).read_text()), category(path)
    S, loose = snap_record(d, cat)
    if S is None: return f"no snap ({loose})"
    while True:  # a piece in a failed test whose numbers snapped may have snapped wrongly: put it back near its floats
        try: score = prove(d, cat, S); break
        except (AssertionError, ArithmeticError) as e:
            redo = [k for i in map(int, re.findall(r"\d+", str(e))) for k in (f"p{i}x", f"p{i}y", f"p{i}t") if k in S and k not in loose]
            if not redo or not str(e).startswith("piece"): return f"snapped, {len(loose)} piece numbers as rationals, proof failed: {e}"
            P, ang = params(d, cat)
            for i in sorted({int(k[1:-1]) for k in redo}):
                if not other_snaps(d, cat, S, P, ang, i):  # no other closed forms fit: the piece goes back next to its floats
                    for k in (f"p{i}x", f"p{i}y", f"p{i}t"):
                        if k in S: q = Fraction(P[k]).limit_denominator(10 ** 9); S[k] = sp.Rational(q.numerator, q.denominator); loose.append(k)
    how = f"snapped, {len(loose)} piece numbers as rationals" if loose else "all snapped"
    if fl(score) > d["score"] + 1e-12: return f"{how}, exact {score} above the stored score: a wrong snap"
    if store:
        d["exact"] = str(score)
        d["exact_config"] = {k: str(v) for k, v in S.items()}
        d["exact_floats"] = exact_floats(d, cat, S, score)
        Path(path).write_text(json.dumps(d, indent=1))
    return f"exact {score} = {fl(score):.9f} (stored {d['score']:.9f})"


def check(path):
    """Reprove a stored exact record from its exact_config."""
    d, cat = json.loads(Path(path).read_text()), category(path)
    S = {k: sp.sympify(v) for k, v in d["exact_config"].items()}
    score = prove(d, cat, S)
    assert sign(score - sp.sympify(d["exact"])) == 0, "exact score differs"
    assert fl(score) <= d["score"] + 1e-9, "exact score above the proven float score"


def selftest():
    """Four unit squares in a square of side 2 prove exact; a smaller square, an overlap and a piece outside must fail."""
    sq = lambda x, y: [4, x, y, math.pi / 4]
    d = {"container": {"shape": "square", "size": 2.0}, "pieces": [sq(-.5, -.5), sq(.5, -.5), sq(-.5, .5), sq(.5, .5)], "score": 2.0}
    S, _ = snap_record(d, "mixed")
    assert prove(d, "mixed", S) == 2, "four squares"
    for name, S2 in (("smaller square", dict(S, S=sp.Rational(199, 100))), ("overlap", dict(S, p0x=sp.Rational(-4, 10))),
                     ("outside", dict(S, p3y=sp.Rational(6, 10)))):
        try: prove(d, "mixed", S2); print("ACCEPTED", name); sys.exit(1)
        except AssertionError as e: print("rejected", name, "-", e)
    c = {"N": 0, "n": 1, "score": 1.0, "config": {"poses": [[0.5, 0.5, 0.0]]}}  # one disk on a cylinder of side 1
    S, _ = snap_record(c, "cylinder")
    assert prove(c, "cylinder", S) == 1, "one disk on a cylinder"
    try: prove(c, "cylinder", dict(S, L=sp.Rational(99, 100))); print("ACCEPTED cylinder too small"); sys.exit(1)
    except AssertionError as e: print("rejected cylinder too small -", e)
    print("selftest ok")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--selftest"]: selftest(); sys.exit()
    if args and args[0] == "--check":
        for f in args[1:]:
            if "exact" in json.loads(Path(f).read_text()): check(f); print("ok ", f)
        sys.exit()
    secs = int(args.pop(args.index("--seconds") + 1)) if "--seconds" in args else 0  # per file; then give up on it
    if "--seconds" in args: args.remove("--seconds")
    import signal
    def timeout(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, timeout)
    for f in args:
        if "exact" in json.loads(Path(f).read_text()): print(f, "already exact", flush=True); continue
        signal.alarm(secs)
        try: out = run(f)
        except TimeoutError: out = f"gave up after {secs} s"
        signal.alarm(0)
        print(f, out, flush=True)
