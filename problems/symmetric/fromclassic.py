# Symmetric records from classic ones: a best packing of n N-gons in a circle (data/classic/N-0-n.json) that already has
# a mirror line or k-fold rotation (to TOL) seeds problems/symmetric/solve.py's descent in that symmetry; the result is
# saved when it beats data/symmetric/<sym>-<N>-<n>.json. verify.py proves it afterwards.
#   uv run -q --with numpy --with scipy python3 problems/symmetric/fromclassic.py [N ...]
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import solve

TOL = 1e-2


def rot(c, a): return (math.cos(a) * c[0] - math.sin(a) * c[1], math.sin(a) * c[0] + math.cos(a) * c[1])


def match(P, N, f, g):
    """Image index of each piece under the map (f on centres, g on angles), or None when some piece has no image."""
    out = []
    for c, t in P:
        u, tt = f(c), g(t)
        j = min(range(len(P)), key=lambda j: math.dist(P[j][0], u))
        d = (P[j][1] - tt) % (2 * math.pi / N)
        if math.dist(P[j][0], u) > TOL or min(d, 2 * math.pi / N - d) > TOL: return None
        out.append(j)
    return out


def seeds(N, P):
    """(sym, axis count, pieces turned into the symmetry's frame) for each symmetry the packing has."""
    for k in range(2, 7):
        if match(P, N, lambda c: rot(c, 2 * math.pi / k), lambda t: t + 2 * math.pi / k):
            ctr = [t for c, t in P if math.hypot(*c) < TOL]
            a = -ctr[0] if ctr else 0.0  # the solver's centre piece has angle 0
            yield f"c{k}", 0, [(rot(c, a), t + a) for c, t in P]
    tried = set()
    for c, _ in P:  # mirror lines through the centre: through a piece's centre, or halfway between two
        for e, _ in P:
            m = ((c[0] + e[0]) / 2, (c[1] + e[1]) / 2) if c != e else c
            if math.hypot(*m) < TOL: continue
            al = math.atan2(m[1], m[0]) % math.pi
            if any(abs(al - b) < 1e-6 for b in tried): continue
            tried.add(al)
            Q = [(rot(q, math.pi / 2 - al), t + math.pi / 2 - al) for q, t in P]  # the line onto the y axis
            if match(Q, N, lambda q: (-q[0], q[1]), lambda t: -t):
                yield "m", sum(abs(q[0]) < TOL for q, _ in Q), Q
                return


def z_from(prob, sym, Q, N):
    """The solver's free variables from a symmetric packing: one piece per orbit, the pieces on the mirror line."""
    p, A = prob.p, prob.A
    z = np.zeros(prob.nf + 2 * prob.q)
    if sym == "m":
        reps = [(q, t) for q, t in Q if q[0] > TOL]
        axis = [(q, t) for q, t in Q if abs(q[0]) <= TOL]
        prob.axis_t = np.array([0.0 if min(t % (2 * math.pi / N), -t % (2 * math.pi / N)) < TOL else math.pi / N for _, t in axis])
        z[3 * p:3 * p + A] = [q[1] for q, _ in axis]
    else:
        k, left, reps = int(sym[1:]), [(q, t) for q, t in Q if math.hypot(*q) > TOL], []
        while left:
            q, t = left[0]; reps.append((q, t))
            imgs = [rot(q, 2 * math.pi * j / k) for j in range(k)]
            left = [(c, s) for c, s in left if min(math.dist(c, u) for u in imgs) > TOL]
    assert len(reps) == p, (sym, len(reps), p)
    z[:p] = [q[0] for q, _ in reps]; z[p:2 * p] = [q[1] for q, _ in reps]; z[2 * p:3 * p] = [t for _, t in reps]
    return prob.lines(z)


def main(Ns):
    for N in Ns:
        for f in sorted((solve.DATA / "classic").glob(f"{N}-0-*.json"), key=lambda f: int(f.stem.split("-")[2])):
            d = json.loads(f.read_text())
            if not d.get("pieces"): continue
            n, C = d["n"], d["container"]
            P = [((x - C["cx"], y - C["cy"]), t) for x, y, t in d["pieces"]]
            for sym, A, Q in seeds(N, P):
                if not solve.layout(sym, N, n, A): continue
                prob = solve.Symmetric(sym, N, n, A)
                try: z = z_from(prob, sym, Q, N)
                except AssertionError: continue
                z, S = prob.descend(z, C["size"] / 2 * (1 + 1e-6))
                path = solve.OUT / f"{sym}-{N}-{n}.json"
                old = solve.existing(path)
                if 2 * S < old - 1e-10:
                    solve.save(prob, z, S, path)
                    print(f"{sym}-{N}-{n}: {old:.9f} -> {2 * S:.9f} (classic {C['size']:.9f})", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [3, 4, 5, 6])
