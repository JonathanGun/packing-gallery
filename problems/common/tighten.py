# Tighten a stored packing onto the configuration its near-contacts define, then snap and prove it exactly.
#   uv run -q --with sympy --with mpmath --with numpy --with scipy python3 problems/common/tighten.py [--seconds N] data/gravity-cup/*.json
#   uv run -q --with sympy --with mpmath --with numpy --with scipy python3 problems/common/tighten.py --selftest
# The solvers stop short of touching (a hinge margin, a stopped descent), so a structured optimum can be missed by 1e-5 and
# then verify_exact.py cannot snap it. Per record:
# 1. Tighten. Constraints within THR of active are linearised: piece-piece (the separating edge of largest gap, a vertex of
#    the other piece on its far side; a disk by its nearest feature), piece-container (walls, discs, the star's notches, a
#    ring's hole, a flower's hub, which every piece must touch). Sequential LP (scipy HiGHS, trust region, a tiny L1 cost
#    on every move so loose pieces stay put) minimises the score to ~1e-14. The constraints left at 0 are the active set.
# 2. Newton. The active set, as equations, at 100 digits (mpmath). Redundant equations are dropped and free directions
#    pinned (a sliding piece's coordinate set to a nearby simple rational) by QR with pivoting, so the system is square;
#    then a Newton solve to ~1e-85 at 100 digits. Every non-active constraint must still hold.
# 3. Snap. Each number is matched at 1e-25 to verify_exact's closed forms, else (PSLQ) to an integer combination of 1, sqrt 2, sqrt 3,
#    sqrt 6 and the square roots already found, times 1, sqrt 2, sqrt 3, else to a root of an integer polynomial of degree
#    2 or 4 (mpmath.findpoly) in radicals; an angle to a rational multiple of pi, else atan of such a number. Container
#    numbers must snap; a piece number that does not is kept as a rational (the proof decides).
# 4. Prove with verify_exact.prove. Store "exact", "exact_config", "exact_floats" only on a pass.
# 5. Floats. When the tightened score is lower than the stored one, the record's pieces become the tightened ones (pieces
#    pushed apart by 4e-10 about the centre, so the separating lines have room; gravity piles are stored as they are, the
#    verifier allows 1e-9) with fresh separating lines (and star notch lines), and the category's verify.py finalizes it:
#    proof, score, and for gravity the balance LP. If it fails, the record is left as it was.
import importlib.util, itertools, json, math, signal, sys, tempfile
from fractions import Fraction
from pathlib import Path
import numpy as np
import scipy.linalg as sla
from scipy.optimize import linprog
import mpmath
from mpmath import mp, mpf
import sympy as sp

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


ve = _load("verify_exact", HERE.with_name("verify_exact.py"))
VERIFY = {"star": "star", "star-free": "star", "reuleaux": "reuleaux", "reuleaux-free": "reuleaux", "gravity": "gravity",
          "gravity-cup": "gravity", "consecutive": "consecutive", "mixed": "mixed", "ring": "ring", "flowers": "flowers", "shrinking": "shrinking"}
GRAVITY_INRADIUS, GRAVITY_BOX = Fraction(1, 2), Fraction(5, 2)
EPS = 4e-10  # float records: piece centres and container scaled by 1 + EPS
DEBUG = False
B = math  # the number backend: math (floats) while tightening, mpmath (100 digits) for Newton


def Q(x): x = Fraction(x); return x.numerator / x.denominator if B is math else mpf(x.numerator) / x.denominator
def PI(): return B.pi
def fl(x): return float(x)


# ---------- the model ----------
class Body:
    """A convex piece (k >= 3 vertices, pad 0) or a disk (k = 0: one point, pad its radius); verts(V) uses backend B."""
    def __init__(self, keys, verts, k, pad=0.0): self.keys, self.verts, self.k, self.pad = keys, verts, k, pad


class Con:
    def __init__(self, keys, f, eq=False): self.keys, self.f, self.eq = list(dict.fromkeys(keys)), f, eq


def regular(i, k, rho):
    """Piece i: a regular k-gon of circumradius rho() (backend numbers), vertices at t + pi/2 + 2 pi j / k; k = 0 a point."""
    memo = {}
    def verts(V):
        x, y = V[f"p{i}x"], V[f"p{i}y"]
        if k == 0: return [(x, y)]
        t = V[f"p{i}t"]
        key = (x, y, t, B is math, mp.prec)
        if key not in memo:  # the same pose is asked for by every constraint on the piece
            if len(memo) > 4096: memo.clear()
            r, c, s = rho(), B.cos(t), B.sin(t)
            memo[key] = [(x + r * (c * cj - s * sj), y + r * (s * cj + c * sj)) for cj, sj in unit_dirs(k)]
        return memo[key]
    return verts


_dirs = {}
def unit_dirs(k):
    """(cos, sin) of pi/2 + 2 pi j / k, j < k, in the backend's numbers."""
    key = (k, B is math, mp.prec)
    if key not in _dirs: _dirs[key] = [(B.cos(PI() / 2 + 2 * PI() * j / k), B.sin(PI() / 2 + 2 * PI() * j / k)) for j in range(k)]
    return _dirs[key]


def unit_normal(a, b):
    nx, ny = b[1] - a[1], a[0] - b[0]; L = B.sqrt(nx * nx + ny * ny); return nx / L, ny / L


class Model:
    def __init__(self, d, cat, balance=True):
        global B
        B = math
        self.d, self.cat = d, cat
        P, self.ang = ve.params(d, cat)
        self.V0, self.fixed = dict(P), set()
        C = d.get("container", {})
        round_ = cat in ("flowers", "ring") or C.get("shape") == "circle"
        if round_ and "p0t" in P: self.fixed.add("p0t")  # the turn of the whole packing
        side = lambda k: (lambda: 1 / (2 * B.sin(PI() / k)))
        self.bodies, rhos = [], []
        for i, p in enumerate(d["pieces"]):
            pad = 0.0
            if cat.startswith("gravity"): k = p[0]; rho = (lambda k: lambda: Q(GRAVITY_INRADIUS) / B.cos(PI() / k))(k)
            elif cat in ("star", "star-free", "reuleaux", "reuleaux-free"):
                k = {"triangle": 3, "square": 4, "pentagon": 5, "disk": 0}[d["piece"]]; rho = side(k) if k else (lambda: 0)
                pad = 0.5 if k == 0 else 0.0
            elif cat == "consecutive": k = 3; rho = (lambda s: lambda: Q(s) / B.sqrt(3))(p[0])
            elif cat == "mixed": k = p[0]; rho = (lambda: Q(1)) if d.get("unit") == "r1" else side(k)
            elif cat == "shrinking": k = d["k"]; rho = (lambda i, k: lambda: Q(Fraction(9, 10) ** i) / (2 * B.sin(PI() / k)))(i, k)
            elif cat in ("flowers", "ring"): k = p[0]; rho = side(k)
            else: raise KeyError(cat)
            keys = [f"p{i}x", f"p{i}y"] + ([f"p{i}t"] if f"p{i}t" in P else [])
            self.bodies.append(Body(keys, regular(i, k, rho), k, pad))
            rhos.append(fl(rho()) + pad)
        self.L = sum(rhos) / len(rhos)  # length scale: a piece's reach
        self.half, self.discs, self.hole, self.notches, self.touch, self.extra = [], [], None, [], False, []
        V0 = self.V0
        ang = lambda a: (lambda: (B.cos(Q(a) * PI()), B.sin(Q(a) * PI())))  # unit normal at angle a pi
        fix = lambda x, y: (lambda: (Q(x), Q(y)))
        if cat.startswith("gravity"):
            Wf = (lambda V: V["W"]) if cat == "gravity-cup" else (lambda V: Q(GRAVITY_BOX))
            Wk = ["W"] if cat == "gravity-cup" else []
            self.half += [(fix(-1, 0), lambda V: Q(0), []), (fix(1, 0), Wf, Wk), (fix(0, -1), lambda V: Q(0), [])]
            if cat == "gravity-cup": self.half.append((fix(0, 1), Wf, Wk)); self.f, self.fk = (lambda V: V["W"]), ["W"]
            else:
                V0["_h"] = max(fl(y) for b in self.bodies for _, y in b.verts(V0))
                self.half.append((fix(0, 1), lambda V: V["_h"], ["_h"])); self.f, self.fk = (lambda V: V["_h"]), ["_h"]
        elif cat in ("star", "star-free"):
            n, free = C["n"], C["free"]
            rr = (lambda V: V["r"]) if free else (lambda V: V["R"] * B.cos(2 * PI() / n) / B.cos(PI() / n))
            ck = ["R", "r"] if free else ["R"]
            for j in range(n): self.half.append((ang(Fraction(1, 2) + Fraction(2 * j + 1, n)), lambda V: V["R"] * B.cos(PI() / n), ck))
            def notch(j):
                def verts(V):
                    a, b = PI() / 2 + 2 * PI() * j / n, PI() / 2 + 2 * PI() * (j + 1) / n
                    c, R, r = PI() / 2 + (2 * j + 1) * PI() / n, V["R"], rr(V)
                    return [(R * B.cos(a), R * B.sin(a)), (R * B.cos(b), R * B.sin(b)), (r * B.cos(c), r * B.sin(c))]
                return verts
            self.notches = [Body(ck, notch(j), 3) for j in range(n)]
            if free: self.extra.append(Con(ck, lambda V: V["R"] * B.cos(PI() / n) - V["r"]))  # r <= R cos(pi/n): at most the n-gon
            self.f = (lambda V: n * V["R"] * V["r"] * B.sin(PI() / n)) if free else (lambda V: V["R"])
            self.fk = ck
        elif cat in ("reuleaux", "reuleaux-free"):
            free = C["free"]
            ck = ["s", "tau"] if free else ["s"]
            tau = (lambda V: V["tau"]) if free else (lambda V: Q(1))
            if free and V0["tau"] == 0:
                self.fixed.add("tau")
                for a in (Fraction(-1, 2), Fraction(1, 6), Fraction(5, 6)): self.half.append((ang(a), lambda V: V["s"] / (2 * B.sqrt(3)), ck))
            else:
                def disc(k):
                    def cr(V):
                        s = V["s"]; rho = s / tau(V)
                        P3 = [(s / B.sqrt(3) * B.cos(a), s / B.sqrt(3) * B.sin(a)) for a in (PI() / 2, 7 * PI() / 6, 11 * PI() / 6)]
                        (ax, ay), (bx, by) = P3[k], P3[(k + 1) % 3]
                        mx, my = (ax + bx) / 2, (ay + by) / 2; h = B.sqrt(mx * mx + my * my); back = B.sqrt(rho * rho - s * s / 4)
                        return (mx - back * mx / h, my - back * my / h), rho
                    return cr
                self.discs = [(disc(k), ck) for k in range(3)]
            def area(V):
                s, t = V["s"], V["tau"]
                if t == 0: return B.sqrt(3) / 4 * s * s
                th = 2 * B.asin(t / 2); return s * s * (B.sqrt(3) / 4 + 3 * (th - B.sin(th)) / (2 * t * t))
            self.f, self.fk = (area if free else (lambda V: V["s"])), ck
        elif cat in ("consecutive", "shrinking", "mixed"):
            self.f, self.fk = (lambda V: V["S"]), ["S"]
            if cat == "consecutive":
                for a in (Fraction(-1, 2), Fraction(1, 6), Fraction(5, 6)): self.half.append((ang(a), lambda V: V["S"] / (2 * B.sqrt(3)), ["S"]))
            elif cat == "shrinking":
                k = d["k"]
                for j in range(k): self.half.append((ang(Fraction(-1, 2) + Fraction(2 * j, k)), lambda V: V["S"] / (2 * B.tan(PI() / k)), ["S"]))
            elif C["shape"] == "circle": self.discs = [(lambda V: ((Q(0), Q(0)), V["S"]), ["S"])]
            else:
                for nx, ny in ((1, 0), (-1, 0), (0, 1), (0, -1)): self.half.append((fix(nx, ny), lambda V: V["S"] / 2, ["S"]))
        elif cat == "ring":
            self.discs = [(lambda V: ((Q(0), Q(0)), V["R"]), ["R"])]
            if V0["r"] > 0: self.hole = (lambda V: V["r"], ["r"])
            else: self.fixed.add("r")
            self.f, self.fk = (lambda V: PI() * (V["R"] ** 2 - V["r"] ** 2)), ["R", "r"]
        elif cat == "flowers":
            self.hole, self.touch = (lambda V: V["r"], ["r"]), True
            self.f, self.fk = (lambda V: V["r"]), ["r"]
        self.contacts = self.gravity_contacts() if cat.startswith("gravity") and balance else []
        self.keys = list(V0)
        self.free = [k for k in self.keys if k not in self.fixed]

    def gravity_contacts(self):
        """Gravity: the record's contacts that carry force stay contacts (equalities), each with its force as a variable
        f<c> >= 0, and every piece stays balanced: 3 equations per piece. Contact [a, b, px, py, nx, ny]: the point is a vertex
        of a or b, the normal (from a to b) a wall's or an edge normal of the other body."""
        W = [b.verts(self.V0) for b in self.bodies]
        Wf = (lambda V: V["W"]) if self.cat == "gravity-cup" else (lambda V: Q(GRAVITY_BOX))
        out = []
        for (a, b, px, py, nx, ny), f in zip(self.d.get("contacts", []), self.d.get("forces", [])):
            if f <= 1e-9: continue
            X = next(((x, q) for x in (b, a) if x >= 0 for q, (vx, vy) in enumerate(W[x]) if math.hypot(vx - px, vy - py) < 1e-7), None)
            if X is None: raise ValueError("a contact point is not a vertex")
            x, q = X
            pt = lambda V, x=x, q=q: self.bodies[x].verts(V)[q]
            if a < 0:
                off = {-1: lambda V: Q(0), -2: lambda V: Q(0), -3: Wf}[a]
                n = {-1: (0, 1), -2: (1, 0), -3: (-1, 0)}[a]
                nf = lambda V, n=n: (Q(n[0]), Q(n[1]))
                g = lambda V, off=off, n=n, pt=pt: _wall_gap(V, n, off, pt)
                keys = self.bodies[x].keys + (["W"] if a == -3 and self.cat == "gravity-cup" else [])
            else:
                y = a if x == b else b
                Wy = W[y]; ky = len(Wy)
                e = max(range(ky), key=lambda e: abs(sum(u * v for u, v in zip(_unit(Wy[e], Wy[(e + 1) % ky]), (nx, ny)))) - abs(_line_gap(Wy[e], Wy[(e + 1) % ky], W[x][q])))
                o = _unit(Wy[e], Wy[(e + 1) % ky]); sg = 1 if o[0] * nx + o[1] * ny > 0 else -1
                nf = lambda V, y=y, e=e, sg=sg, ky=ky: tuple(sg * c for c in unit_normal(self.bodies[y].verts(V)[e], self.bodies[y].verts(V)[(e + 1) % ky]))
                def g(V, y=y, e=e, ky=ky, pt=pt):
                    Wv = self.bodies[y].verts(V); a0, c0 = Wv[e], Wv[(e + 1) % ky]; un = unit_normal(a0, c0); w = pt(V)
                    return un[0] * (w[0] - a0[0]) + un[1] * (w[1] - a0[1])
                keys = self.bodies[x].keys + self.bodies[y].keys
            c = len(out)
            self.V0[f"f{c}"] = f
            out.append((a, b, pt, nf, Con(keys, g, eq=True), keys + [f"f{c}"]))
        return out

    def balance(self):
        """Per piece: forces sum to (0, 1) (the weight) and their torque about the centroid is 0."""
        rows = []
        for p in range(len(self.bodies)):
            mine = [(c, 1 if b == p else -1, pt, nf, ks) for c, (a, b, pt, nf, _, ks) in enumerate(self.contacts) if p in (a, b)]
            keys = sum((ks for *_, ks in mine), []) + self.bodies[p].keys
            def comp(V, mine=mine, p=p, j=0):
                F = [Q(0), Q(0), Q(0)]
                cx, cy = V[f"p{p}x"], V[f"p{p}y"]
                for c, s, pt, nf, _ in mine:
                    (wx, wy), (nx, ny), f = pt(V), nf(V), V[f"f{c}"]
                    F[0] += s * f * nx; F[1] += s * f * ny; F[2] += s * f * ((wx - cx) * ny - (wy - cy) * nx)
                return F[0], F[1] - 1, F[2]
            for j in range(3): rows.append(Con(keys, lambda V, comp=comp, j=j: comp(V)[j], eq=True))
        return rows

    # ----- constraints near active at V (features picked in floats), each g(V) >= 0 (or == 0) -----
    def cons(self, V, thr):
        Vf = {k: fl(v) for k, v in V.items()}
        global B
        b0, B = B, math
        try: return self._cons(Vf, thr)
        finally: B = b0

    def _cons(self, V, thr):
        out = []
        W = [b.verts(V) for b in self.bodies]
        for bi, b in enumerate(self.bodies):
            for q, (x, y) in enumerate(W[bi]):
                for hi, (nf, off, ok) in enumerate(self.half):
                    n = nf()
                    if off(V) - n[0] * x - n[1] * y - b.pad < thr:
                        out.append(Con(b.keys + ok, lambda V, b=b, q=q, nf=nf, off=off: off(V) - nf()[0] * b.verts(V)[q][0] - nf()[1] * b.verts(V)[q][1] - b.pad))
                for cf, ck in self.discs:
                    (cx, cy), rad = cf(V)
                    if rad - math.hypot(x - cx, y - cy) - b.pad < thr:
                        def g(V, b=b, q=q, cf=cf):
                            (cx, cy), rad = cf(V); x, y = b.verts(V)[q]
                            return rad - B.sqrt((x - cx) ** 2 + (y - cy) ** 2) - b.pad
                        out.append(Con(b.keys + ck, g))
            if self.hole:
                rf, rk = self.hole
                g = self.point_feature(b, (0.0, 0.0), V, inside=False)
                if g is not None:
                    f = lambda V, g=g, rf=rf: g(V) - rf(V)
                    if self.touch or f(V) < thr: out.append(Con(b.keys + rk, f, eq=self.touch))
        out += [c for c in self.extra if c.f(V) < thr]
        near = lambda A, Bb: self.pair(A, Bb, V, thr)
        for i, j in itertools.combinations(range(len(self.bodies)), 2): out += near(self.bodies[i], self.bodies[j])
        for b in self.bodies:
            for nb in self.notches: out += near(b, nb)
        if self.contacts:
            out += [c[4] for c in self.contacts]
            out += [Con([f"f{c}"], lambda V, c=c: V[f"f{c}"]) for c in range(len(self.contacts))]
            out += self.balance()
        return out

    def point_feature(self, b, p, V, inside):
        """Distance from the fixed point p to convex body b's boundary (b a polygon, p outside it) as a function of V:
        its nearest edge's line or nearest vertex, picked now."""
        Wb = b.verts(V)
        if b.k == 0: return lambda V, b=b: B.sqrt((b.verts(V)[0][0] - p[0]) ** 2 + (b.verts(V)[0][1] - p[1]) ** 2)
        best = None
        for e in range(len(Wb)):
            (ax, ay), (bx, by) = Wb[e], Wb[(e + 1) % len(Wb)]
            dx, dy = bx - ax, by - ay
            s = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)
            sc = min(1.0, max(0.0, s))
            dist = math.hypot(ax + sc * dx - p[0], ay + sc * dy - p[1])
            if best is None or dist < best[0]: best = (dist, e, s)
        _, e, s = best
        k = len(Wb)
        if 1e-9 < s < 1 - 1e-9:
            def g(V, e=e):
                Wv = b.verts(V); a, c = Wv[e], Wv[(e + 1) % k]; nx, ny = unit_normal(a, c)
                return nx * (p[0] - a[0]) + ny * (p[1] - a[1])
            return g
        v = e if s <= 1e-9 else (e + 1) % k
        return lambda V, v=v: B.sqrt((b.verts(V)[v][0] - p[0]) ** 2 + (b.verts(V)[v][1] - p[1]) ** 2)

    def pair(self, A, Bb, V, thr):
        WA, WB = A.verts(V), Bb.verts(V)
        ca = (sum(x for x, _ in WA) / len(WA), sum(y for _, y in WA) / len(WA))
        cb = (sum(x for x, _ in WB) / len(WB), sum(y for _, y in WB) / len(WB))
        ra = max(math.hypot(x - ca[0], y - ca[1]) for x, y in WA) + A.pad
        rb = max(math.hypot(x - cb[0], y - cb[1]) for x, y in WB) + Bb.pad
        if math.hypot(ca[0] - cb[0], ca[1] - cb[1]) - ra - rb > thr: return []
        keys = A.keys + Bb.keys
        if A.k == 0 and Bb.k == 0:
            f = lambda V: B.sqrt((A.verts(V)[0][0] - Bb.verts(V)[0][0]) ** 2 + (A.verts(V)[0][1] - Bb.verts(V)[0][1]) ** 2) - A.pad - Bb.pad
            return [Con(keys, f)] if f(V) < thr else []
        if A.k == 0 or Bb.k == 0:
            D, P = (A, Bb) if A.k == 0 else (Bb, A)
            p0 = D.verts(V)[0]
            Wp = P.verts(V); k = len(Wp)
            best = min(range(k), key=lambda e: _seg_dist(p0, Wp[e], Wp[(e + 1) % k]))
            (ax, ay), (bx, by) = Wp[best], Wp[(best + 1) % k]
            s = ((p0[0] - ax) * (bx - ax) + (p0[1] - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)
            if 1e-9 < s < 1 - 1e-9:
                def f(V, e=best):
                    Wv = P.verts(V); a, c = Wv[e], Wv[(e + 1) % k]; nx, ny = unit_normal(a, c); x, y = D.verts(V)[0]
                    return nx * (x - a[0]) + ny * (y - a[1]) - D.pad
            else:
                v = best if s <= 1e-9 else (best + 1) % k
                def f(V, v=v):
                    w, (x, y) = P.verts(V)[v], D.verts(V)[0]; return B.sqrt((x - w[0]) ** 2 + (y - w[1]) ** 2) - D.pad
            return [Con(keys, f)] if f(V) < thr else []
        best = None
        for (P, Qb, WP, WQ) in ((A, Bb, WA, WB), (Bb, A, WB, WA)):
            for e in range(len(WP)):
                a, c = WP[e], WP[(e + 1) % len(WP)]; nx, ny = unit_normal(a, c)
                gaps = [nx * (x - a[0]) + ny * (y - a[1]) for x, y in WQ]
                if best is None or min(gaps) > best[0]: best = (min(gaps), P, Qb, e, gaps)
        _, P, Qb, e, gaps = best
        k = P.k
        out = []
        for q, gq in enumerate(gaps):
            if gq < thr:
                def f(V, P=P, Qb=Qb, e=e, q=q):
                    Wv = P.verts(V); a, c = Wv[e], Wv[(e + 1) % k]; nx, ny = unit_normal(a, c); x, y = Qb.verts(V)[q]
                    return nx * (x - a[0]) + ny * (y - a[1])
                out.append(Con(keys, f))
        return out

def _unit(a, b):
    nx, ny = b[1] - a[1], a[0] - b[0]; L = math.hypot(nx, ny); return nx / L, ny / L


def _line_gap(a, b, w):
    n = _unit(a, b); return n[0] * (w[0] - a[0]) + n[1] * (w[1] - a[1])


def _wall_gap(V, n, off, pt):
    """A wall contact: the vertex on the wall line. n is the wall's normal into the box; off its position."""
    w = pt(V)
    if n == (0, 1): return w[1]
    if n == (1, 0): return w[0]
    return off(V) - w[0]


def _seg_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    s = min(1.0, max(0.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return math.hypot(a[0] + s * dx - p[0], a[1] + s * dy - p[1])


# ---------- the generic part: any problem with V0, keys, free, fixed, ang, L, f, fk, cons ----------
# A problem (Model below, or a caller's own) has: V0 {name: float}, the start; keys (all names) and free (those that move;
# the rest, fixed, keep V0); ang (names that are angles); L, a length scale; f(V), the score to minimise, and fk, the names
# it depends on; cons(V, thr) -> [Con], every constraint within thr of active at V, g(V) >= 0 (or == 0 with eq=True). cons
# picks features (which edge, which vertex) from float(V[k]); each Con.f must compute with the backend tighten.B (math or
# mpmath: B.cos, B.sin, B.sqrt, B.pi) so that it runs both in floats and at 100 digits. Then
#   V, pins, note = tighten(problem)        # V: {name: mpf} solving the active set to ~1e-85 L, or None with note
#   S, loose = snap(problem, V, pins)       # sympy closed forms, or (None, name) when a non-piece number has none
def jac(cons, V, keys, h):
    """d g / d V by central differences, only over each constraint's own keys."""
    idx = {k: c for c, k in enumerate(keys)}
    J = np.zeros((len(cons), len(keys)))
    for r, c in enumerate(cons):
        for k in c.keys:
            if k not in idx: continue
            v = V[k]; V[k] = v + h; fp = c.f(V); V[k] = v - h; fm = c.f(V); V[k] = v
            J[r, idx[k]] = fl((fp - fm) / (2 * h))
    return J


def grad_f(M, V, keys, h): return jac([Con(M.fk, M.f)], V, keys, h)[0]


def tighten(M, pin_tols=(1e-3, 1e-5, 1e-8)):
    """Sequential LP, then Newton at 100 digits on the active set. (V, pins, "") or (None, None, why)."""
    global B
    Vf, why = slp(M)
    if Vf is None: return None, None, f"tighten failed: {why}"
    B = math; f0 = M.f(Vf)
    for tol in pin_tols:
        V, pins = newton(M, Vf, tol * max(1, M.L))
        if V is None: continue
        B = math; f1 = M.f({k: fl(v) for k, v in V.items()})
        B = mpmath
        if f1 <= f0 + 1e-10 * max(1, abs(f0)): return V, pins, ""  # a fold (score flat in a free angle) can pin a wrong value
        pins = f"Newton score {f1:.12g} above the SLP's {f0:.12g}"
    return None, Vf, f"no Newton point ({pins})"


# ---------- 1. sequential LP ----------
def restore(M, V, thr, rounds=3):
    """Second-order correction: least-norm moves back onto the violated and equality constraints."""
    keys = M.free
    for _ in range(rounds):
        cs = M.cons(V, thr)
        g = np.array([c.f(V) for c in cs]); eq = np.array([c.eq for c in cs], bool)
        bad = eq | (g < 0)
        if not bad.any() or np.abs(g[bad]).max() < 1e-15 * M.L: break
        cs = [c for c, b in zip(cs, bad) if b]
        J = jac(cs, V, keys, 1e-7 * M.L)
        dz = np.linalg.lstsq(J, -g[bad], rcond=None)[0]
        V = dict(V); V.update({k: V[k] + dz[c] for c, k in enumerate(keys)})
    return V



def slp(M, iters=400):
    global B
    B = math
    V = {k: float(v) for k, v in M.V0.items()}
    L, keys = M.L, M.free
    thr, Dmax = 0.05 * L, 0.01 * L
    D, mu = 1e-3 * L, 1e4
    def merit(V):
        cs = M.cons(V, thr); g = np.array([c.f(V) for c in cs])
        eq = np.array([c.eq for c in cs], bool)
        return M.f(V) + mu * (np.maximum(-g[~eq], 0).sum() + np.abs(g[eq]).sum())
    m0 = merit(V)
    for _ in range(iters):
        cs = M.cons(V, thr)
        g = np.array([c.f(V) for c in cs]); eq = np.array([c.eq for c in cs], bool)
        J = jac(cs, V, keys, 1e-7 * L); gf = grad_f(M, V, keys, 1e-7 * L)
        n = len(keys); kappa = 1e-6 * max(np.abs(gf).max(), 1e-12)
        keep = eq | (g <= D * np.abs(J).sum(axis=1) * 1.01 + 1e-15 * L)  # rows that can bind inside the trust region
        g, eq, J = g[keep], eq[keep], J[keep]
        A = np.hstack([-J, J])
        res = linprog(np.r_[gf + kappa, -gf + kappa], A_ub=A[~eq] if (~eq).any() else None, b_ub=g[~eq] / D if (~eq).any() else None,
                      A_eq=-A[eq] if eq.any() else None, b_eq=-g[eq] / D if eq.any() else None, bounds=(0, 1), method="highs")
        if res.status != 0:
            if D >= Dmax: return None, "LP infeasible"
            D = min(4 * D, Dmax); continue
        u = res.x[:n] - res.x[n:]
        dz = D * u
        V2 = dict(V); V2.update({k: V[k] + dz[c] for c, k in enumerate(keys)})
        V2 = restore(M, V2, thr)
        m2 = merit(V2)
        step = np.abs(dz).max()
        if step < 1e-14 * L: break  # converged: the LP finds nothing to gain
        if DEBUG: print(f"  slp D {D:.1e} step {step:.1e} f {M.f(V2):.12f} merit {m2 - m0:+.1e} u {np.abs(u).max():.2f}")
        if m2 <= m0 + 1e-15 * L:
            V, m0 = V2, m2
            D = min(2 * D, Dmax) if np.abs(u).max() > 0.99 else min(Dmax, max(4 * step, 1e-15 * L))
            if step < 1e-14 * L: break
        else:
            D /= 4
            if D < 1e-15 * L: break
    return V, None


# ---------- 2. Newton on the active set ----------
def nice(v, angle, tol):
    """A simple number within tol of v: a rational (times pi for an angle) of small denominator, else v as a rational."""
    x = v / math.pi if angle else v
    for D in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 120):
        q = Fraction(x).limit_denominator(D)
        if abs(float(q) - x) * (math.pi if angle else 1) <= tol: return q, angle
    q = Fraction(v).limit_denominator(10 ** 15); return q, False


def newton(M, Vf, pin_tol):
    """100-digit point solving the active set, or (None, why)."""
    global B
    L = M.L
    cs = M.cons(Vf, 0.05 * L)
    B = math
    gv = np.array([c.f(Vf) for c in cs])
    act = [c for c, g in zip(cs, gv) if c.eq or abs(g) < 1e-8 * L]
    keys = M.free
    J = jac(act, dict(Vf), keys, 1e-7 * L) if act else np.zeros((0, len(keys)))
    rows, dep = [], []
    if act:
        _, R, piv = sla.qr(J.T, pivoting=True, mode="economic")
        dg = np.abs(np.diag(R)); r = int((dg > 1e-7 * dg.max()).sum()) if dg.size and dg.max() > 0 else 0
        rows = sorted(piv[:r])
        _, R2, piv2 = sla.qr(J[rows], pivoting=True, mode="economic")
        dep = sorted(piv2[:r])
    dep_keys = [keys[c] for c in dep]
    pins = {k: nice(Vf[k], k in M.ang, pin_tol) for k in keys if k not in dep_keys}
    mp.dps = 100; B = mpmath
    V = {k: mpf(v) for k, v in Vf.items()}
    for k in M.fixed: V[k] = mpf(M.V0[k]) if not isinstance(M.V0[k], float) else mpf(M.V0[k])
    for k, (q, isang) in pins.items(): V[k] = (mpf(q.numerator) / q.denominator) * (mp.pi if isang else 1)
    eqs = [act[r] for r in rows]
    h = mpf(10) ** -35
    Jd, last = None, None
    for it in range(40):
        g = [c.f(V) for c in eqs]
        err = max((abs(x) for x in g), default=mpf(0))
        if err < mpf(10) ** -85 * L: break
        if Jd is None or err > last * mpf(10) ** -6: Jd = jac(eqs, V, dep_keys, h)  # a new Jacobian only when the old one is slow
        last = err
        try: dz = np.linalg.solve(Jd, -np.array([fl(x) for x in g]))
        except np.linalg.LinAlgError: return None, "singular active set"
        for c, k in enumerate(dep_keys): V[k] += mpf(dz[c])
    else: return None, f"Newton stalled at {fl(err):.1e}"
    bad = max((abs(c.f(V)) for c in act), default=mpf(0))
    if bad > mpf(10) ** -60: return None, f"active set inconsistent ({fl(bad):.1e})"
    for c in M.cons(V, 0.05 * L):  # every constraint, features picked at the new point
        v = c.f(V)
        if (abs(v) if c.eq else -v) > mpf(10) ** -60: return None, f"infeasible after Newton ({fl(v):.1e})"
    return V, pins


# ---------- 3. snap ----------
X = sp.Symbol("x")


def ident(v, tol, basis=()):
    """A closed form within tol of the mpf v, or None. basis: (expr, value) pairs already known (the container's numbers):
    v may be an integer combination of them, 1, sqrt 2, sqrt 3, sqrt 6 over a common denominator (PSLQ)."""
    vs = sp.Float(mpmath.nstr(v, 100), 100)
    for e in ve.snaps(fl(v)):
        if abs(sp.N(e, 100) - vs) < tol: return e
    if basis:
        B0 = [(sp.Integer(1), mpf(1)), (sp.sqrt(2), mp.sqrt(2)), (sp.sqrt(3), mp.sqrt(3)), (sp.sqrt(6), mp.sqrt(6))] + list(basis)
        for _ in range(len(B0)):
            rel = mpmath.pslq([v] + [b for _, b in B0], tol=mpf(10) ** -75, maxcoeff=10 ** 5, maxsteps=10 ** 5)
            if not rel: break
            if rel[0] == 0:  # a relation among the basis itself (sqrt 5 and cos(pi/5), say): drop its last member, retry
                last = max(i for i, c in enumerate(rel[1:]) if c); B0 = B0[:last] + B0[last + 1:]; continue
            e = sp.expand(-sum(sp.Integer(c) * x for c, (x, _) in zip(rel[1:], B0)) / rel[0])
            if abs(sp.N(e, 100) - vs) < tol: return e
            break
    for deg in (2, 4):
        c = mpmath.findpoly(v, deg, maxcoeff=10 ** 9)
        if not c: continue
        poly = sp.Poly([int(x) for x in c], X)
        for fac, _ in sp.factor_list(poly.as_expr())[1]:
            if sp.degree(fac, X) > 4: continue
            parts = [fac] if sp.degree(fac, X) <= 2 else [q for ext in (sp.sqrt(3), sp.sqrt(2), sp.sqrt(5), sp.sqrt(6))
                                                         for q, _ in sp.factor_list(fac, extension=ext)[1] if sp.degree(q, X) <= 2] + [fac]
            for q in parts:  # a quartic as two quadratics over Q(sqrt c) has nested square roots for roots
                for root in sp.solve(q, X):
                    if abs(sp.im(sp.N(root, 100))) > 1e-80 or abs(sp.N(root, 100) - vs) >= tol: continue
                    root = sp.sqrtdenest(sp.radsimp(root))
                    if sp.count_ops(root) < 80: return root
    return None


def ident_angle(t, tol, basis=()):
    t2 = t % (2 * mp.pi)
    for q in range(1, 121):
        p_ = int(mpmath.nint(t2 / mp.pi * q))
        if abs(p_ * mp.pi / q - t2) < tol and math.gcd(p_, q) == 1: return sp.pi * sp.Rational(p_, q)
    w = ident(mpmath.tan(t2), tol, basis)
    if w is None: return None
    return sp.atan(w) + (sp.pi if mpmath.cos(t2) < 0 else 0)


R5, S5 = sp.sqrt(5), sp.sqrt(10 - 2 * sp.sqrt(5))
PENTA = {sp.sqrt(50 - 10 * R5): R5 * S5, sp.sqrt(10 + 2 * R5): S5 * (1 + R5) / 2, sp.sqrt(sp.Rational(5, 8) - R5 / 8): S5 / 4,
         sp.sqrt(sp.Rational(5, 8) + R5 / 8): S5 * (1 + R5) / 8, sp.sqrt(5 - R5): S5 / sp.sqrt(2), sp.sqrt(5 + R5): S5 * (1 + R5) / (2 * sp.sqrt(2))}


def tidy(e):
    """Pentagon numbers: the basis has sqrt(50 - 10 sqrt 5) = sqrt 5 sqrt(10 - 2 sqrt 5) and the like side by side, so PSLQ
    sums come out long. Write each in s = sqrt(10 - 2 sqrt 5) and collect; keep the shorter form."""
    if not e.has(R5): return e
    t = sp.collect(sp.expand(e.xreplace(PENTA)), S5, sp.factor)
    return t if sp.count_ops(t) <= sp.count_ops(e) and abs(sp.N(t - e, 60)) < 1e-50 else e


def trig_basis(M):
    """For each k-gon angle pi/k of the problem past sqrt 2, sqrt 3 (k = 5, 7, 8, ...): cos(pi/k)^i and sin(pi/k) cos(pi/k)^i,
    i below the degree of cos(pi/k), so that numbers in Q(cos, sin) of that angle are found by PSLQ."""
    d = getattr(M, "d", {})  # a caller's own problem may set ks (the k-gons it has) instead of bodies and d
    ks = set(getattr(M, "ks", ())) | {b.k for b in getattr(M, "bodies", ()) if b.k} | ({d["container"]["n"]} if d.get("container", {}).get("shape") == "star" else set())
    out = []
    for k in sorted(ks - {3, 4, 6}):
        c, sn = sp.cos(sp.pi / k), sp.sin(sp.pi / k)
        deg = sp.degree(sp.minimal_polynomial(sp.cos(sp.pi / k), X), X)
        for i in range(deg):
            for e in (c ** i, sn * c ** i):
                if e != 1: out.append((e, mpf(str(sp.N(e, 110)))))
    return out


def snap(M, V, pins):
    """Closed forms for every number but forces and helpers: pins as set, angles and the rest identified at 1e-25."""
    S, loose, basis = {}, [], trig_basis(M)
    for k in M.keys:
        if k == "_h" or k.startswith("f"): continue
        if k in pins:
            q, isang = pins[k]; S[k] = sp.Rational(q.numerator, q.denominator) * (sp.pi if isang else 1); continue
        e = ident_angle(V[k], mpf(10) ** -25, basis) if k in M.ang else ident(V[k], mpf(10) ** -25 * max(1, abs(V[k])), basis)
        if e is None:
            if not k.startswith("p"): return None, k
            q = Fraction(fl(V[k])).limit_denominator(10 ** 12); e = sp.Rational(q.numerator, q.denominator); loose.append(k)
        S[k] = e = tidy(e)
        for a in sorted(e.atoms(sp.Pow), key=sp.default_sort_key):  # its square roots, and them times sqrt 2, sqrt 3: a field basis
            if a.exp == sp.Rational(1, 2) and a not in (sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)) and all(a != b for b, _ in basis):
                basis += [(a * c, mpf(str(sp.N(a * c, 110)))) for c in (1, sp.sqrt(2), sp.sqrt(3))]
    if loose: S = nudge(M, V, S, loose)
    return S, loose


def nudge(M, V, S, loose):
    """Loose coordinates are rationals within 1e-12 of contact, so they may cross it: move them (least norm) to a gap of
    1e-11 L from every constraint they touch, contact equalities too. A float record and the balance LP take gaps <= 1e-9."""
    global B
    B, L = math, M.L
    Vf = {k: fl(V[k]) for k in M.keys}; Vf.update({k: fl(e) for k, e in S.items()})
    cs = [c for c in M.cons(Vf, 1e-9 * L) if set(c.keys) & set(loose)]
    if not cs: return S
    g = np.array([c.f(Vf) for c in cs]); want = np.maximum(g, 1e-11 * L)
    want[np.array([c.eq for c in cs], bool)] = 1e-11 * L
    dz = np.linalg.lstsq(jac(cs, Vf, loose, 1e-7 * L), want - g, rcond=None)[0]
    S2, V2 = dict(S), dict(Vf)
    for c, k in enumerate(loose):
        q = Fraction(Vf[k] + dz[c]).limit_denominator(10 ** 15); S2[k] = sp.Rational(q.numerator, q.denominator); V2[k] = fl(S2[k])
    ok = all(c.f(V2) > 5e-12 * L for c in M.cons(V2, 1e-9 * L) if set(c.keys) & set(loose))
    return S2 if ok else S


# ---------- 5. float records ----------
def piece_lines(bodies, Vf, pad_ok=True):
    """A separating line [i, j, phi, c] per pair: the best of the edge normals and the centre direction."""
    W = [b.verts(Vf) for b in bodies]
    out = []
    for i, j in itertools.combinations(range(len(bodies)), 2):
        A, Bb = bodies[i], bodies[j]
        cands = []
        for P, WP, s in ((A, W[i], 1), (Bb, W[j], -1)):
            if P.k:
                for e in range(len(WP)):
                    nx, ny = unit_normal(WP[e], WP[(e + 1) % len(WP)]); cands.append(math.atan2(s * ny, s * nx))
        ca = [sum(c) / len(W[i]) for c in zip(*W[i])]; cb = [sum(c) / len(W[j]) for c in zip(*W[j])]
        cands.append(math.atan2(cb[1] - ca[1], cb[0] - ca[0]))
        for P, D, s in ((A, Bb, 1), (Bb, A, -1)):  # disk against polygon: from the polygon's nearest point to the centre
            if D.k == 0 and P.k:
                WP, p = P.verts(Vf), D.verts(Vf)[0]
                e = min(range(len(WP)), key=lambda e: _seg_dist(p, WP[e], WP[(e + 1) % len(WP)]))
                a, c = WP[e], WP[(e + 1) % len(WP)]; dx, dy = c[0] - a[0], c[1] - a[1]
                t = min(1, max(0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
                cands.append(math.atan2(s * (p[1] - a[1] - t * dy), s * (p[0] - a[0] - t * dx)))
        best = None
        for phi in cands:
            u = (math.cos(phi), math.sin(phi))
            hi = max(u[0] * x + u[1] * y for x, y in W[i]) + A.pad
            lo = min(u[0] * x + u[1] * y for x, y in W[j]) - Bb.pad
            if best is None or lo - hi > best[0]: best = (lo - hi, phi, (lo + hi) / 2)
        out.append([i, j, best[1], best[2]])
    return out


def notch_lines(M, Vf):
    """Star: per piece i and notch j a line through the inner corner v, [i, j, phi], the notch on its far side."""
    out = []
    for i, b in enumerate(M.bodies):
        Wb = b.verts(Vf)
        for j, nb in enumerate(M.notches):
            T1, T2, v = nb.verts(Vf)
            cands = []
            for T in (T1, T2):  # u perpendicular to T - v, turned 1e-12 toward T; the cone test below keeps the right side
                for s in (-1, 1): cands.append(math.atan2(T[1] - v[1], T[0] - v[0]) + s * (math.pi / 2 - 1e-12))
            if b.k:
                for e in range(len(Wb)):
                    nx, ny = unit_normal(Wb[e], Wb[(e + 1) % len(Wb)]); cands.append(math.atan2(ny, nx))
            cx, cy = sum(x for x, _ in Wb) / len(Wb), sum(y for _, y in Wb) / len(Wb)
            cands.append(math.atan2(v[1] - cy, v[0] - cx))
            cands.append(math.atan2(T1[1] + T2[1], T1[0] + T2[0]))  # the chord's normal: a notch nearly flat (r near R cos(pi/n))
            for x, y in Wb:
                a = math.atan2(y - v[1], x - v[0]); cands += [a + math.pi / 2, a - math.pi / 2]
            best = None
            for phi in cands:
                u = (math.cos(phi), math.sin(phi))
                if min(u[0] * (T[0] - v[0]) + u[1] * (T[1] - v[1]) for T in (T1, T2)) < 1e-20: continue
                gap = -max(u[0] * (x - v[0]) + u[1] * (y - v[1]) for x, y in Wb) - b.pad
                if best is None or gap > best[0]: best = (gap, phi)
            out.append([i, j, best[1]])
    return out


def float_record(M, V):
    """The tightened packing as a float record (exact fields dropped), not yet finalized."""
    global B
    B = math
    d, cat = json.loads(json.dumps(M.d)), M.cat
    for k in ("exact", "exact_config", "exact_floats", "contacts", "forces"): d.pop(k, None)
    s = 1.0 if cat.startswith("gravity") else 1 + EPS
    Vf = {k: fl(v) for k, v in V.items()}
    for i, p in enumerate(d["pieces"]):
        p[-3], p[-2] = Vf[f"p{i}x"] * s, Vf[f"p{i}y"] * s
        if f"p{i}t" in Vf: p[-1] = Vf[f"p{i}t"] % (2 * math.pi)
    Vs = dict(Vf); Vs.update({f"p{i}{c}": Vf[f"p{i}{c}"] * s for i in range(len(d["pieces"])) for c in "xy"})
    C = d.get("container")
    if cat in ("star", "star-free"):
        C["R"] = Vf["R"] * s; Vs["R"] = C["R"]
        if C["free"]: C["r"] = min(Vf["r"] * s, C["R"] * math.cos(math.pi / C["n"]) * (1 - 1e-15)); Vs["r"] = C["r"]
    if cat in ("reuleaux", "reuleaux-free"):
        C["s"] = Vf["s"] * s
        if C["free"]: C["tau"] = Vf["tau"]
    if cat == "gravity-cup": d["width"] = Vf["W"]
    d["lines"] = piece_lines(M.bodies, Vs)
    if M.notches: d["notches"] = notch_lines(M, Vs)
    d["verified"] = False
    return d


def finalize(d, cat, name):
    """Run the category's verify.py finalize on d in a scratch copy; the finalized record, or None with why."""
    vm = _load(f"verify_{VERIFY[cat]}", ROOT / "problems" / VERIFY[cat] / "verify.py")
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / cat / name; p.parent.mkdir()
        p.write_text(json.dumps(d, indent=1))
        try: vm.finalize(p)
        except (AssertionError, KeyError, IndexError, ValueError) as e: return None, str(e)[:80]
        return json.loads(p.read_text()), None


# ---------- the run ----------
def attempt(d, cat, name, balance=True):
    """One tightening: (record or None, exact or None, note, relative move of the score)."""
    global B
    B = math
    M = Model(d, cat, balance)
    f0 = fl(M.f(dict(M.V0)))
    V, pins, note = tighten(M)
    if V is None:
        if pins is None: return None, None, note, 0.0
        V = {k: mpf(v) for k, v in pins.items()}
    B = mpmath
    moved = (f0 - fl(M.f(V))) / abs(f0) if f0 else 0.0
    S = exact = None
    if not note:
        S, loose = snap(M, V, pins)
        if S is None: note = f"no closed form for {loose}"
        else:
            try: exact = ve.prove(d, cat, S)
            except (AssertionError, ArithmeticError) as e: note = f"proof failed: {str(e)[:60]}"
    fin, why = finalize(float_record(M, V), cat, name)
    if fin is None:
        note += f"; float record failed: {why}"
        if cat.startswith("gravity"): return None, None, note, moved  # the tightened pile must balance
    new = fin if fin is not None and fin["score"] < d["score"] - 1e-12 else d
    if exact is not None:
        if fl(exact) > new["score"] + 1e-9: note += f"; exact {exact} above the score"; exact = None
        else: new = dict(new, exact=str(exact), exact_config={k: str(v) for k, v in S.items()}, exact_floats=ve.exact_floats(new, cat, S, exact))
    return (new if new is not d else None), exact, note.strip("; "), moved


def run(path, store=True):
    """Tighten, snap, prove, store; gravity tries with the record's supports kept balanced and without (then the balance LP
    decides), and keeps the lower score."""
    path = Path(path)
    d, cat = json.loads(path.read_text()), ve.category(path)
    if "exact" in d: return "already exact"
    if d.get("trivial"): return "trivial"
    tries = [attempt(d, cat, path.name, bal) for bal in ((True, False) if cat.startswith("gravity") else (True,))]
    key = lambda t: (t[0]["score"] if t[0] else d["score"], t[1] is None)
    new, exact, note, moved = min(tries, key=key)
    if new is not None and store: path.write_text(json.dumps(new, indent=1))
    res = f"score {d['score']:.9f} -> {(new or d)['score']:.9f}, tightened by {moved:.1e}"
    if exact is not None: res = f"exact {exact} = {fl(exact):.9f}; " + res
    return res + (f"  [{note}]" if note else "")


def selftest():
    """Triangles of sides 1 and 2, a little loose and turned, in a triangle of side 3.001 tighten to side exactly 3."""
    r3 = math.sqrt(3)  # side 2 in the top corner, side 1 under it on the base: heights add up to the side-3 triangle's
    d = {"n": 2, "pieces": [[1, 0.003, -r3 / 2 + 1 / (2 * r3) + 1e-4, 1e-4], [2, -0.0002, r3 - 2 / r3 - 3e-4, -2e-4]],
         "container": {"shape": "triangle", "size": 3.001}, "lines": [], "score": 3.001}
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "consecutive" / "c.json"; p.parent.mkdir(); p.write_text(json.dumps(d))
        print(run(p))
        d2 = json.loads(p.read_text())
        assert d2.get("exact") == "3" and d2["score"] <= 3.000000002, d2.get("exact")
    print("selftest ok")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--selftest"]: selftest(); sys.exit()
    secs = int(args.pop(args.index("--seconds") + 1)) if "--seconds" in args else 0
    if "--seconds" in args: args.remove("--seconds")
    def timeout(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, timeout)
    for f in args:
        signal.alarm(secs)
        try: out = run(f)
        except TimeoutError: out = f"gave up after {secs} s"
        except Exception as e: out = f"error {type(e).__name__}: {str(e)[:100]}"
        signal.alarm(0)
        print(f, out, flush=True)
