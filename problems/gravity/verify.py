# Check a gravity pile: n regular k-gons of inradius 0.5 in an open box 0 <= x <= W, y >= 0 (W = 2.5, or the file's "width"), each in
# frictionless static equilibrium. A cup file ("cup": true) is an open square cup: width W = rim height, every piece at or below
# the rim (no lid, so no contact up there), and its score is W.
#   uv run -q --with mpmath --with scipy python3 problems/gravity/verify.py data/gravity/*.json          # solve forces, store, mark verified
#   uv run -q --with mpmath python3 problems/gravity/verify.py --check data/gravity/*.json               # recheck stored forces only
#   uv run -q --with mpmath --with scipy python3 problems/gravity/verify.py --selftest                   # broken piles must fail
# Piece [k, x, y, t]: centroid (x, y), vertices at angles t + pi/2 + 2 pi j / k, circumradius 0.5 / cos(pi / k) (inradius 0.5).
# 1. Overlap (interval arithmetic, mpmath.iv at 30 digits): each pair's line (phi, c) has every vertex of i at u.w <= c + TOL/2
#    and of j at u.w >= c - TOL/2, and every vertex has x >= -TOL, x <= W + TOL, y >= -TOL (a cup: also y <= W + TOL). So nothing overlaps by more
#    than TOL = 1e-9. The score is the proven top of the pile, rounded up at 1e-9.
# 2. Contacts (floats): a piece vertex within TOL of the floor or a wall; for two pieces, the separating axis of largest gap
#    (an edge normal) if that gap is <= TOL, with the points of the other piece within TOL of that edge, clipped to it. A
#    corner on an edge is one point, an edge on an edge two (the ends of the shared segment). Stored as [a, b, px, py, nx, ny]:
#    the normal points from body a to body b (pieces 0..n-1; -1 floor, -2 left wall, -3 right wall).
# 3. Balance: every piece weighs 1 (all pieces are the same polygon, so any common weight is the same problem). Contact
#    forces f >= 0 act along the normals, +f on b and -f on a; per piece sum Fx = 0, sum Fy = 1 (against the weight) and
#    torque about the centroid = 0, each to within FTOL. The forces come from a feasibility LP, or from the file with --check.
# Balanced is not stable: a square standing on one corner exactly over its centroid passes.
# Bowl ("container": {"shape": "bowl", "R": R}): the lower half disk x^2 + y^2 <= R^2, y <= 0, centre at the origin, no lid.
#    Containment is proven like the cup's: every vertex has x^2 + y^2 <= (R + TOL)^2 and y <= TOL. Wall contacts are the
#    vertices within TOL of the arc, body -4, normal -v/|v| (towards the centre). A convex piece inside a disk meets the arc
#    only at vertices (the farthest point of a segment from the centre is an end), so there is no edge-on-arc contact.
#    The score is R, rounded up at 1e-9.
# Tilt ("tilt": true): a box pile scored by the largest angle theta such that it balances, held fixed, with gravity turned
#    by theta to the left and also to the right. Turned left, the weight is (-sin, -cos) theta; divided by cos theta the
#    balance is A f = v + t u, u = (1, 0, 0) per piece, t = tan theta, so one LP gives the feasible t interval [s_lo, s_hi]:
#    t_left = s_hi, t_right = -s_lo (unbounded: capped at 90 degrees). The interval is convex, so the pile balances at every
#    angle between. tilt_deg = min of the two angles, rounded down at 1e-6 degrees; the file stores forces that balance
#    the pile upright and at tilt_deg - EPS on each side (forces_left, forces_right), each to FTOL. The score is tilt_deg,
#    higher is better.
import copy, json, math, sys
from pathlib import Path
from mpmath import iv, mpf, ceil

iv.dps = 30
TOL, FTOL, W = 1e-9, 1e-6, 2.5
EPS, TMAX = 1e-6, 1e6  # tilt: degrees below tilt_deg where balance is proven; t = tan theta above TMAX counts as 90 degrees
ARC = -4  # body index of the bowl's arc


def rho(k): return 0.5 / math.cos(math.pi / k)


def width(d): return d.get("width", W)


def bowl(d): return d["container"]["R"] if d.get("container", {}).get("shape") == "bowl" else None


def verts(k, x, y, t): return [(x + rho(k) * math.cos(t + math.pi / 2 + 2 * math.pi * j / k), y + rho(k) * math.sin(t + math.pi / 2 + 2 * math.pi * j / k)) for j in range(k)]


def iverts(k, x, y, t):
    r = iv.mpf(0.5) / iv.cos(iv.pi / k)
    return [(iv.mpf(x) + r * iv.cos(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * j / k), iv.mpf(y) + r * iv.sin(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * j / k)) for j in range(k)]


def pair_contacts(A, B, a, b):
    """Contact points between convex CCW polygons A (body a) and B (body b), as [r, i, px, py, nx, ny] rows."""
    best = None
    for R, I, r, i in ((A, B, a, b), (B, A, b, a)):
        for e in range(len(R)):
            (x0, y0), (x1, y1) = R[e], R[(e + 1) % len(R)]
            L = math.hypot(x1 - x0, y1 - y0); nx, ny = (y1 - y0) / L, (x0 - x1) / L
            sep = min(nx * vx + ny * vy for vx, vy in I) - (nx * x0 + ny * y0)
            if best is None or sep > best[0]: best = (sep, R, I, r, i, e, nx, ny)
    sep, R, I, r, i, e, nx, ny = best
    if sep > TOL: return []
    (x0, y0), (x1, y1) = R[e], R[(e + 1) % len(R)]
    h, tx, ty = nx * x0 + ny * y0, -ny, nx
    lo, hi = sorted((tx * x0 + ty * y0, tx * x1 + ty * y1))
    near = [j for j, (vx, vy) in enumerate(I) if nx * vx + ny * vy - h <= TOL]
    pts = []
    if len(near) == 1:
        vx, vy = I[near[0]]
        if lo - TOL <= tx * vx + ty * vy <= hi + TOL: pts = [(vx, vy)]
    elif len(near) == 2:
        (ux, uy), (vx, vy) = I[near[0]], I[near[1]]
        su, sv = tx * ux + ty * uy, tx * vx + ty * vy
        a0, a1 = max(lo, min(su, sv)), min(hi, max(su, sv))
        for s in ([a0] if a1 - a0 < 1e-12 else [a0, a1]) if a1 >= a0 - TOL else []:
            f = 0.5 if abs(sv - su) < 1e-15 else (s - su) / (sv - su)
            pts.append((ux + f * (vx - ux), uy + f * (vy - uy)))
    return [[r, i, px, py, nx, ny] for px, py in pts]


def contacts(pieces, W=W, R=None):
    """Contacts of a box pile, or with R of a bowl pile (arc contacts only: the bowl has no floor or walls)."""
    P = [verts(*p) for p in pieces]
    out = []
    for i, V in enumerate(P):
        for vx, vy in V:
            if R is not None:
                r = math.hypot(vx, vy)
                if r >= R - TOL: out.append([ARC, i, vx, vy, -vx / r, -vy / r])
                continue
            if vy <= TOL: out.append([-1, i, vx, vy, 0.0, 1.0])
            if vx <= TOL: out.append([-2, i, vx, vy, 1.0, 0.0])
            if vx >= W - TOL: out.append([-3, i, vx, vy, -1.0, 0.0])
    for i in range(len(P)):
        for j in range(i + 1, len(P)): out += pair_contacts(P[i], P[j], i, j)
    return out


def matrix(pieces, cs):
    """Rows (Fx, Fy, torque) per piece, a column per contact; the right side is (0, 1, 0) per piece."""
    n = len(pieces)
    A = [[0.0] * len(cs) for _ in range(3 * n)]
    for c, (a, b, px, py, nx, ny) in enumerate(cs):
        for body, s in ((b, 1), (a, -1)):
            if body < 0: continue
            cx, cy = pieces[body][1], pieces[body][2]
            A[3 * body][c] += s * nx; A[3 * body + 1][c] += s * ny
            A[3 * body + 2][c] += s * ((px - cx) * ny - (py - cy) * nx)
    return A, [0.0, 1.0, 0.0] * n


def residual(A, rhs, f): return max([abs(sum(a * x for a, x in zip(row, f)) - r) for row, r in zip(A, rhs)], default=0.0)


def tilt_rhs(n, deg):
    """Right side for gravity turned by deg degrees (> 0 to the left, < 0 to the right), per unit weight."""
    a = math.radians(deg)
    return [math.sin(a), math.cos(a), 0.0] * n


def solve_forces(pieces, cs, rhs=None):
    """Nonnegative contact forces that balance every piece, or None (feasibility LP, least L1 residual).
    rhs: the per-piece load (default upright, (0, 1, 0) per piece; see tilt_rhs)."""
    import numpy as np
    from scipy.optimize import linprog
    A, up = matrix(pieces, cs)
    rhs = up if rhs is None else rhs
    A = np.array(A).reshape(len(rhs), len(cs)); m = len(cs); q = len(rhs)
    res = linprog(np.r_[np.zeros(m), np.ones(2 * q)], A_eq=np.hstack([A, np.eye(q), -np.eye(q)]), b_eq=rhs, bounds=(0, None), method="highs")
    if res.status != 0: return None
    f = [max(0.0, float(v)) for v in res.x[:m]]  # the LP solver can return -1e-17; the residual is checked after
    return f if residual(A.tolist(), rhs, f) <= FTOL else None


def tilt_lp(pieces, cs):
    """(t_left, t_right): the largest tan theta each way at which the pile balances (None: unbounded, i.e. 90 degrees);
    None if it balances at no t. Max and min of s over A f - s u = v, f >= 0, each row met to 1e-8 (slack variables)."""
    import numpy as np
    from scipy.optimize import linprog
    A, rhs = matrix(pieces, cs)
    q, m = len(rhs), len(cs)
    A = np.array(A).reshape(q, m)
    u = np.array([1.0, 0.0, 0.0] * len(pieces))
    Aeq = np.hstack([A, -u[:, None], np.eye(q), -np.eye(q)])
    bounds = [(0, None)] * m + [(-TMAX, TMAX)] + [(0, 1e-8)] * (2 * q)
    out = []
    for sign in (-1, 1):  # minimise -s (s_hi), then s (s_lo)
        c = np.zeros(m + 1 + 2 * q); c[m] = sign
        res = linprog(c, A_eq=Aeq, b_eq=rhs, bounds=bounds, method="highs")
        if res.status != 0: return None
        out.append(float(res.x[m]))
    hi, lo = out
    return (None if hi >= TMAX * (1 - 1e-9) else hi), (None if -lo >= TMAX * (1 - 1e-9) else -lo)


def tilt_deg(t):
    """Angle in degrees of t = tan theta; None (unbounded) is 90."""
    return 90.0 if t is None else math.degrees(math.atan(t))


def tilt_score(pieces, cs):
    """min(theta_left, theta_right) in degrees, with (t_left, t_right); None if the pile does not balance upright."""
    t = tilt_lp(pieces, cs)
    if t is None: return None
    th = min(tilt_deg(t[0]), tilt_deg(t[1]))
    return (th, t) if th >= 0 else None


def check_geometry(d, contain=True):
    """Raise unless no two pieces overlap by more than TOL and all lie in the box; return a proven bound on the top."""
    k, n, pieces, Wd = d["k"], d["n"], d["pieces"], width(d)
    assert 3 <= k <= 8 and isinstance(n, int) and n >= 1, (k, n)
    assert len(pieces) == n and all(p[0] == k for p in pieces), f"want {n} pieces with {k} sides"
    V = [iverts(*p) for p in pieces]
    seen = set()
    for i, j, phi, c in d["lines"]:
        ux, uy, c = iv.cos(iv.mpf(phi)), iv.sin(iv.mpf(phi)), iv.mpf(c)
        for wx, wy in V[i]: assert (ux * wx + uy * wy - c).b <= TOL / 2, f"pieces {i} and {j} overlap"
        for wx, wy in V[j]: assert (ux * wx + uy * wy - c).a >= -TOL / 2, f"pieces {i} and {j} overlap"
        seen.add((min(i, j), max(i, j)))
    assert seen == {(i, j) for i in range(n) for j in range(i + 1, n)}, "a pair has no separating line"
    R = bowl(d)
    if R is not None:
        R2 = (iv.mpf(R) + TOL) ** 2
        for P in V:
            for wx, wy in P:
                assert (wx * wx + wy * wy).b <= R2.a, "piece outside the bowl"
                assert wy.b <= TOL, "piece above the rim of the bowl"
        assert not contain or R <= d["score"], "score below the bowl"
        return mpf(R)
    top = mpf(-1)
    for P in V:
        for wx, wy in P:
            assert wx.a >= -TOL and wx.b <= Wd + TOL and wy.a >= -TOL, "piece outside the box"
            assert not d.get("cup") or wy.b <= Wd + TOL, "piece above the rim"
            top = max(top, mpf(wy.b))
    assert not contain or (Wd if d.get("cup") else top) <= d["height" if d.get("tilt") else "score"], "score below the pile or the cup"
    return top


def check(d):
    """Full check of a finalized pile: geometry, stored contacts equal the recomputed ones, stored forces balance."""
    check_geometry(d)
    cs, given = contacts(d["pieces"], width(d), bowl(d)), d["contacts"]
    assert len(cs) == len(given) and all(max(abs(x - y) for x, y in zip(c, g)) <= 1e-9 for c, g in zip(cs, given)), "stored contacts differ"
    f = d["forces"]
    assert len(f) == len(cs) and min(f, default=0) >= 0, "forces must be one per contact and nonnegative"
    A, rhs = matrix(d["pieces"], cs)
    assert residual(A, rhs, f) <= FTOL, f"not balanced: residual {residual(A, rhs, f):.2e}"
    if d.get("tilt"):
        a = max(0.0, d["tilt_deg"] - EPS)
        assert d["score"] == d["tilt_deg"] and 0 <= a <= 90
        for key, deg in (("forces_left", a), ("forces_right", -a)):
            f = d[key]
            assert len(f) == len(cs) and min(f, default=0) >= 0, f"{key} must be one per contact and nonnegative"
            r = residual(A, tilt_rhs(len(d["pieces"]), deg), f)
            assert r <= FTOL, f"not balanced tilted {deg:+.6f} degrees: residual {r:.2e}"


def finalize(path):
    d = json.loads(path.read_text())
    top = check_geometry(d, contain=False)
    if d.get("cup"): top = mpf(width(d))  # the cup's size is its width; check_geometry proved every piece is below the rim
    cs = contacts(d["pieces"], width(d), bowl(d))
    f = solve_forces(d["pieces"], cs)
    assert f is not None, "no balancing contact forces"
    score = float(ceil(top * 10 ** 9) / 10 ** 9)
    if score < top: score = float((ceil(top * 10 ** 9) + 1) / 10 ** 9)
    d.update(score=score, contacts=cs, forces=f, verified=True)
    if not d.get("cup") and bowl(d) is None: d["height"] = score
    if d.get("tilt"):
        ts = tilt_score(d["pieces"], cs)
        assert ts is not None, "no tilt interval"
        th = math.floor(min(ts[0], 90.0) * 10 ** 6) / 10 ** 6
        a = max(0.0, th - EPS)
        fl, fr = (solve_forces(d["pieces"], cs, tilt_rhs(len(d["pieces"]), deg)) for deg in (a, -a))
        assert fl is not None and fr is not None, "not balanced just below the tilt angle"
        d.update(score=th, tilt_deg=th, t_left=ts[1][0], t_right=ts[1][1], forces_left=fl, forces_right=fr)
    check(d)
    path.write_text(json.dumps(d, indent=1))
    return d["score"]


def selftest():
    r3 = rho(3)  # triangle circumradius 1: inradius 0.5, so 2 x inradius = r3 across a shared edge
    flat = lambda x, y: [4, x, y, math.pi / 4]  # square of side 1 with its sides level
    def pile(k, pieces, lines=(), n=None, **kw):
        return dict({"k": k, "n": n or len(pieces), "pieces": pieces, "lines": list(lines), "score": 99}, **kw)
    # triangle T1 upright on the floor; T2 shares its right edge (normal at 30 degrees), slid up that edge by s
    def leaning(s):
        c1 = (1.25, 0.5); nx, ny = math.cos(math.pi / 6), math.sin(math.pi / 6)
        c2 = (c1[0] + r3 * nx - s * ny, c1[1] + r3 * ny + s * nx)
        return pile(3, [[3, *c1, 0.0], [3, *c2, math.pi]], [[0, 1, math.pi / 6, nx * c1[0] + ny * c1[1] + 0.5]])
    good = {"square flat on the floor": pile(4, [flat(1, 0.5)]),
            "two squares side by side": pile(4, [flat(0.5, 0.5), flat(1.5, 0.5)], [[0, 1, 0.0, 1.0]]),
            "square on a corner over its centroid (balanced, not stable)": pile(4, [[4, 1.25, rho(4), 0.0]]),
            "square stacked on a square": pile(4, [flat(1, 0.5), flat(1.2, 1.5)], [[0, 1, math.pi / 2, 1.0]]),
            "square filling a cup of width 1": pile(4, [flat(0.5, 0.5)], width=1.0, cup=True),
            "two squares stacked in a cup of width 2": pile(4, [flat(0.5, 0.5), flat(0.5, 1.5)], [[0, 1, math.pi / 2, 1.0]], width=2.0, cup=True)}
    bad = {"floating": pile(4, [flat(1, 1)]),
           "tipping on a corner": pile(4, [[4, 1.25, rho(4) * math.cos(0.3), 0.3]]),
           "leaning on a slope": leaning(0.2),
           "overlap": pile(4, [flat(0.5, 0.5), flat(1.2, 0.5)], [[0, 1, 0.0, 0.85]]),
           "wrong n": pile(4, [flat(1, 0.5)], n=2),
           "out of the box": pile(4, [flat(-0.2, 0.5)]),
           "wrong piece": pile(4, [[3, 0.5, 0.5, 0.0]]),
           "above the rim of the cup": pile(4, [flat(0.5, 0.5), flat(0.5, 1.5)], [[0, 1, math.pi / 2, 1.0]], width=1.0, cup=True),
           "leaning on a lid that is not there": pile(4, [[4, 0.5, rho(4) * math.cos(0.3), 0.3]], width=1.0, cup=True)}
    tmp = Path(__import__("tempfile").mkdtemp())
    for name, d in good.items():
        (tmp / "g.json").write_text(json.dumps(d)); finalize(tmp / "g.json"); check(json.loads((tmp / "g.json").read_text()))
        print("passes  ", name)
    for name, d in bad.items():
        try: (tmp / "b.json").write_text(json.dumps(d)); finalize(tmp / "b.json"); print("ACCEPTED", name); sys.exit(1)
        except AssertionError as e: print("rejected", name, "-", str(e)[:50])
    # bowl: one square flat with its top edge on the rim, lower corners on the arc (R^2 = 1/4 + 1)
    Rq = math.sqrt(1.25)
    bowl_good = {"square in a bowl, corners on the arc": pile(4, [flat(0, -0.5)], container={"shape": "bowl", "R": Rq}),
                 "two squares side by side in a bowl": pile(4, [flat(-0.5, -0.5), flat(0.5, -0.5)], [[0, 1, 0.0, 0.0]], container={"shape": "bowl", "R": math.sqrt(2)})}
    bowl_bad = {"square floating in a bowl": pile(4, [flat(0, -0.5)], container={"shape": "bowl", "R": Rq + 0.01}),
                "square off-centre on one corner in a bowl": pile(4, [[4, 0.3, -math.sqrt(4 - 0.09) + rho(4), 0.0]], container={"shape": "bowl", "R": 2.0}),
                "square through the arc": pile(4, [flat(0, -0.5)], container={"shape": "bowl", "R": Rq - 0.01}),
                "square above the rim of the bowl": pile(4, [flat(0, -0.4)], container={"shape": "bowl", "R": 2.0})}
    # tilt: a lone square slides at any tilt (0 degrees); two squares turned by a, wedged from wall to wall on the floor
    # a diamond (square turned 45 degrees) whose lower edges rest at their midpoints on the inner corners of two flat
    # squares against the walls: the side squares slide off first, at tan theta = 1/3
    Wd = 2 + math.sqrt(0.5); c = Wd / 2
    diamond = pile(4, [flat(0.5, 0.5), flat(Wd - 0.5, 0.5), [4, c, 1 + math.sqrt(0.125), 0.0]],
                   [[0, 1, 0.0, c], [0, 2, math.pi / 4, math.sqrt(0.5) * 2], [1, 2, 3 * math.pi / 4, math.sqrt(0.5) * (1 - (Wd - 1))]], tilt=True, width=Wd)
    for name, d, lo, hi in (("one square, no tilt", pile(4, [flat(1, 0.5)], tilt=True), 0, 0),
                            ("square in each corner, no tilt", pile(4, [flat(0.5, 0.5), flat(2.0, 0.5)], [[0, 1, 0.0, 1.25]], tilt=True), 0, 0),
                            ("two squares wall to wall, 90 degrees", pile(4, [flat(0.5, 0.5), flat(1.5, 0.5)], [[0, 1, 0.0, 1.0]], tilt=True, width=2.0), 90, 90),
                            ("diamond on two squares, atan(1/3)", diamond, math.degrees(math.atan(1 / 3)) - EPS, math.degrees(math.atan(1 / 3)) + EPS)):
        (tmp / "t.json").write_text(json.dumps(d)); finalize(tmp / "t.json"); e = json.loads((tmp / "t.json").read_text()); check(e)
        assert lo <= e["tilt_deg"] <= hi, (name, e["tilt_deg"])
        print("passes  ", name, e["tilt_deg"])
    for name, d in bowl_good.items():
        (tmp / "g.json").write_text(json.dumps(d)); finalize(tmp / "g.json"); check(json.loads((tmp / "g.json").read_text()))
        print("passes  ", name)
    for name, d in bowl_bad.items():
        try: (tmp / "b.json").write_text(json.dumps(d)); finalize(tmp / "b.json"); print("ACCEPTED", name); sys.exit(1)
        except AssertionError as e: print("rejected", name, "-", str(e)[:50])
    d = json.loads((tmp / "t.json").read_text()); d["tilt_deg"] = d["score"] = 5.0
    try: check(d); print("ACCEPTED tilt raised to 5 degrees"); sys.exit(1)
    except AssertionError as e: print("rejected tilt raised to 5 degrees -", str(e)[:40])
    d = json.loads((tmp / "g.json").read_text()); d["forces"][0] += 0.1
    try: check(d); print("ACCEPTED bad forces"); sys.exit(1)
    except AssertionError as e: print("rejected stored forces off by 0.1 -", str(e)[:40])
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest": selftest(); sys.exit()
    only = "--check" in sys.argv
    bad = 0
    for f in [Path(a) for a in sys.argv[1:] if a != "--check"]:
        try:
            if only:
                d = json.loads(f.read_text()); check(d); assert d["verified"]
                print(f"ok  {f.name}  {d['score']:.9f}")
            else:
                print(f"ok  {f.name}  {finalize(f):.9f}")
        except AssertionError as e:
            bad += 1; print(f"BAD {f.name}: {e}")
    sys.exit(1 if bad else 0)
