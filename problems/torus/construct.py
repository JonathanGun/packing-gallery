# Lattice fits: torus packings cut from periodic plane packings.
#   uv run -q --with numpy python3 problems/torus/construct.py --fam sq --N 3 --P 1-50 --out fits/
# A motif is a periodic packing of the plane: a cell basis C (columns u, w) and m pieces per cell, maybe with a free
# parameter s (the slide between rows). Motifs: rows of triangles or squares with slide s, rows of disks, the hexagon
# tiling, the densest lattice (m = 1) and double lattice (m = 2) of the shape found by a local search, and small dense
# torus records (any torus packing is a periodic plane packing with m = P).
# Square and hexagonal tori. For every sublattice of index n of the motif lattice (Hermite form, Lagrange-reduced, for
# every s on a grid) the linear map A = L_n B X^-1 takes its basis X onto the torus basis L_n B (B the unit square or
# 60-degree rhombus, L_n the side of a torus with the area of n cells). The fit is good when A is nearly a similarity:
# kappa = s1 / s2 of its singular values, from kappa + 1 / kappa = |A|_F^2 / |det A|. Rank fits by L_n sqrt(kappa); for
# the best few, the cell A C of the torus's superlattice is fixed, so place one cell's m pieces in it (centres A p,
# angles turned by the rotation closest to A), free them (piece 0 stays put) and minimise the scale they need by
# Nelder-Mead, repeat the cell n times, drop pieces down to P, and read off L. The scale is exact: for pieces i, j at
# offset d it is min over the facets f of K_i - K_j with u_f . d > 0 of h_f / (u_f . d); the torus needs the largest.
# Free tori (score sqrt|det(b1, b2)|): n cells of a motif, on its sublattice of index n nearest a square, n = ceil(P/m).
# Writes OUT/<fam>-<N>-<P>-<k>.json, k = 0 the best fit, in the gallery's data format with the fit in "fit" and in
# "spec": one cell's pieces, the superlattice basis C1, M, the torus basis T and the dropped pieces (the packing is the
# cell repeated over the cosets Z^2 / M Z^2, in order, folded into T, minus the dropped ones). Poses
# follow PolyPack: vertex j at (x, y) + R (cos a_j, sin a_j), a_j = theta + pi/2 + 2 pi j / N, R = 1 / (2 sin(pi / N));
# N = 0 is a disk of diameter 1.
import argparse, json, math
from pathlib import Path
import numpy as np

R3 = math.sqrt(3)
TORUS = {"sq": np.array([[1.0, 0.0], [0.0, 1.0]]), "hex": np.array([[1.0, 0.5], [0.0, R3 / 2]])}  # columns b1, b2 at L = 1
GRID = np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), indexing="ij"), -1).reshape(-1, 2).astype(float)  # (0, 0) at 12


def circ(N): return 0.5 if N == 0 else 1 / (2 * math.sin(math.pi / N))


def area(N): return math.pi / 4 if N == 0 else N / (4 * math.tan(math.pi / N))


def support(N, th, phi):
    """Support value of the regular N-gon at angle th in direction phi (broadcasts)."""
    t = np.mod(phi - th - np.pi / 2, 2 * np.pi / N)
    return circ(N) * np.cos(np.minimum(t, 2 * np.pi / N - t))


def pair_scale(N, xy, th, B):
    """S[i, j]: the least uniform scale of centres and lattice B at which piece j (every lattice copy) clears piece i.
    B must be reduced, and the scale small enough that only copies within two cells can touch."""
    k = len(xy)
    d = xy[None] - xy[:, None]
    Bi = np.array([[B[1, 1], -B[0, 1]], [-B[1, 0], B[0, 0]]]) / (B[0, 0] * B[1, 1] - B[0, 1] * B[1, 0])
    D = (d - np.round(d @ Bi.T) @ B.T)[:, :, None, :] + GRID @ B.T
    with np.errstate(divide="ignore", invalid="ignore"):
        if N == 0:
            lam = 1 / np.hypot(D[..., 0], D[..., 1])
        else:
            nrm = th[:, None] + np.pi / 2 + np.pi / N + 2 * np.pi * np.arange(N) / N  # outward edge normals
            ang = np.concatenate([np.broadcast_to(nrm[:, None], (k, k, N)), np.broadcast_to(nrm[None] + np.pi, (k, k, N))], -1)
            H = support(N, th[:, None, None], ang) + support(N, th[None, :, None], ang + np.pi)  # h of K_i - K_j
            proj = D[..., 0, None] * np.cos(ang)[:, :, None] + D[..., 1, None] * np.sin(ang)[:, :, None]
            lam = np.where(proj > 1e-300, H[:, :, None] / proj, np.inf).min(-1)
    lam[np.arange(k), np.arange(k), 12] = 0
    return lam.max(-1)


def reduce(B):
    """Lagrange-reduced basis (columns) of the lattice spanned by the columns of B, right-handed."""
    u, w = B[:, 0].copy(), B[:, 1].copy()
    if u @ u > w @ w: u, w = w, u
    while True:
        w = w - round((u @ w) / (u @ u)) * u
        if w @ w >= (u @ u) * (1 - 1e-12): break
        u, w = w, u
    return np.stack([u, w if u[0] * w[1] - u[1] * w[0] > 0 else -w], 1)


def cell_scale(N, xy, th, C): return pair_scale(N, xy, th, reduce(C)).max()


def nelder_mead(f, x0, step, iters=300):
    n = len(x0)
    pts = [np.array(x0, float)] + [np.array(x0, float) + step * np.eye(n)[i] for i in range(n)]
    val = [f(p) for p in pts]
    for _ in range(iters):
        o = np.argsort(val); pts = [pts[i] for i in o]; val = [val[i] for i in o]
        c = np.mean(pts[:-1], 0)
        xr = c + (c - pts[-1]); fr = f(xr)
        if fr < val[0]:
            xe = c + 2 * (c - pts[-1]); fe = f(xe)
            pts[-1], val[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < val[-2]: pts[-1], val[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c); fc = f(xc)
            if fc < val[-1]: pts[-1], val[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]; val = [val[0]] + [f(p) for p in pts[1:]]
    i = int(np.argmin(val))
    return pts[i], val[i]


def refine_cell(N, xy, th, C, rounds=3):
    """Free the m pieces of one cell of the lattice C (piece 0 stays put): minimise the scale they need."""
    Cr, m = reduce(C), len(xy)
    unpack = lambda v: (np.vstack([xy[:1], v[m:].reshape(-1, 2)]), v[:m])
    f = lambda v: pair_scale(N, *unpack(v), Cr).max()
    v = np.concatenate([th, xy[1:].ravel()])
    best = f(v)
    if N == 0 and m == 1: return xy, th, best
    for r in range(rounds):
        v2, b2 = nelder_mead(f, v, 0.02 / (r + 1))
        if b2 >= best - 1e-15: break
        v, best = v2, b2
    return (*unpack(v), best)


# ---------- motifs: (name, C(s) for an array of s -> (G, 2, 2), cell poses [(x, y, theta)], grid of s) ----------
def cells(rows): return lambda s: np.array([[np.ones_like(s), s], [np.zeros_like(s), rows(s)]]).transpose(2, 0, 1)


def builtin(N):
    G = np.linspace(0, 1, 200, endpoint=False)
    if N == 3: return [("tri-rows", cells(lambda s: R3 / 2 + 0 * s), [(0.5, R3 / 6, 0.0), (1.0, R3 / 3, math.pi)], G)]
    if N == 4: return [("sq-rows", cells(lambda s: 1 + 0 * s), [(0.5, 0.5, math.pi / 4)], G)]
    if N == 6: return [("hex-tiling", lambda s: np.broadcast_to(np.array([[R3, R3 / 2], [0, 1.5]]), (len(s), 2, 2)), [(0.0, 0.0, 0.0)], np.zeros(1))]
    if N == 0:  # rows of touching disks, the next row slid by s and resting on it; s = 1/2 is the hexagonal lattice
        return [("disk-rows", cells(lambda s: np.sqrt(1 - np.minimum(s % 1, 1 - s % 1) ** 2)), [(0.0, 0.0, 0.0)], np.linspace(0, 0.5, 101))]
    return []


def fixed(name, C, poses): return (name, lambda s, C=C: np.broadcast_to(C, (len(s), 2, 2)), [tuple(p) for p in poses], np.zeros(1))


def from_record(path):
    r = json.loads(Path(path).read_text())
    return fixed(f"record {r['family']}/{r['N']}/{r['P']}", r["score"] * TORUS[r["family"]], r["config"]["poses"])


def opt_motif(N, m, starts=40, seed=1):
    """Densest lattice (m = 1) or double lattice (m = 2) packing of the N-gon found by Nelder-Mead from random starts:
    cell [[1, x], [0, y]] times the scale it needs; minimise the cell area."""
    rng = np.random.default_rng(seed + 100 * N + m)

    def unpack(v):
        C = np.array([[1.0, v[0]], [0.0, abs(v[1]) + 1e-9]])
        return C, np.vstack([[0.0, 0.0], v[2 + m:].reshape(-1, 2)]), v[2:2 + m]

    def f(v):
        C, xy, th = unpack(v)
        return cell_scale(N, xy, th, C) ** 2 * C[1, 1]
    best = None
    for _ in range(starts):
        th0 = rng.uniform(0, 2 * np.pi)
        v = np.concatenate([[rng.uniform(-0.5, 0.5), rng.uniform(0.6, 1.4) * m], [th0, th0 + np.pi][:m], rng.uniform(0, 1, 2 * (m - 1))])
        for r in range(3): v, val = nelder_mead(f, v, 0.1 / (r + 1), 400)
        if best is None or val < best[0]: best = (val, v)
    C, xy, th = unpack(best[1])
    lam = cell_scale(N, xy, th, C)
    return fixed(f"{'lattice' if m == 1 else 'double lattice'} {N}", lam * C, [(x * lam, y * lam, t) for (x, y), t in zip(xy, th)])


def motifs_for(N, records, motif_P, nrec, cache):
    """Built-in motifs, the cached optimised lattices, and the nrec densest records of the shape with P <= motif_P."""
    out = builtin(N)
    if N not in (0, 4, 6):
        c = json.loads(cache.read_text()) if cache.exists() else {}
        for m in (1, 2):
            key = f"{N}-{m}"
            if key not in c:
                name, Cf, cell, _ = opt_motif(N, m)
                c[key] = {"name": name, "C": Cf(np.zeros(1))[0].tolist(), "poses": [list(p) for p in cell]}
                cache.write_text(json.dumps(c, indent=1))
            out.append(fixed(c[key]["name"], np.array(c[key]["C"]), c[key]["poses"]))
    dens = lambda r: r["P"] * area(N) / (r["score"] ** 2 * np.linalg.det(TORUS[r["family"]]))
    pool = sorted((r for r in records.values() if 1 < r[0]["P"] <= motif_P), key=lambda r: -dens(r[0]))[:nrec]
    return out + [from_record(f) for _, f in pool]


# ---------- fits ----------
def hnfs(n):
    """Every sublattice of index n of Z^2 as its Hermite form [[a, b], [0, d]], a d = n, 0 <= b < a."""
    return [(a, b, n // a) for a in range(1, n + 1) if n % a == 0 for b in range(a)]


def reduce_many(u, w):
    """Lagrange reduction of many bases at once (arrays (..., 2))."""
    u, w = u.copy(), w.copy()
    sw = (u * u).sum(-1) > (w * w).sum(-1)
    u[sw], w[sw] = w[sw].copy(), u[sw].copy()
    for _ in range(80):
        w = w - np.round((u * w).sum(-1) / (u * u).sum(-1))[..., None] * u
        sw = (w * w).sum(-1) < (u * u).sum(-1) * (1 - 1e-12)
        if not sw.any(): break
        u[sw], w[sw] = w[sw].copy(), u[sw].copy()
    return u, w


def kappa(A):
    F = (A ** 2).sum((-1, -2)) / np.abs(np.linalg.det(A))
    return (F + np.sqrt(np.maximum(F * F - 4, 0))) / 2


def rank_sublattices(motif, fam, n):
    """For each sublattice of index n: (proxy L_n sqrt(kappa), s, integer basis M in motif-lattice coordinates)."""
    name, Cf, cell, grid = motif
    H = np.array(hnfs(n), float)  # (h, 3)
    C = Cf(grid)  # (G, 2, 2)
    c1, c2 = C[:, :, 0], C[:, :, 1]
    u = H[:, None, 0, None] * c1[None]  # C (a, 0)
    w = H[:, None, 1, None] * c1[None] + H[:, None, 2, None] * c2[None]  # C (b, d)
    u, w = reduce_many(u, w)
    B = TORUS[fam]
    variants = [(u, w), (u, -w), (w, u), (w, -u)] if fam == "hex" else [(u, w)]
    best = np.full(u.shape[:2], np.inf); pick = np.zeros(u.shape[:2], int)
    for k, (p, q) in enumerate(variants):
        X = np.stack([p, q], -1)  # columns
        kp = kappa(B @ np.linalg.inv(X))
        better = kp < best
        best[better], pick[better] = kp[better], k
    Ln = np.sqrt(n * np.abs(np.linalg.det(C)) / np.linalg.det(B))[None]
    prox = Ln * np.sqrt(best)
    j = prox.argmin(1)  # best s per sublattice
    out = []
    for i in range(len(H)):
        p, q = variants[pick[i, j[i]]]
        X = np.stack([p[i, j[i]], q[i, j[i]]], -1)
        M = np.rint(np.linalg.solve(C[j[i]], X)).astype(int)
        out.append((float(prox[i, j[i]]), float(grid[j[i]]), M))
    return out


def place(motif, s, M, fam):
    """One cell of the fit (motif, s, M) mapped into the torus: centres, angles, torus basis T0 (the sublattice's area),
    side L_n, the cell A C of the superlattice and the cosets Z^2 / M Z^2."""
    name, Cf, cell, _ = motif
    C, B = Cf(np.array([s]))[0], TORUS[fam]
    X = C @ M
    Ln = math.sqrt(abs(np.linalg.det(X)) / np.linalg.det(B))
    T0 = Ln * B
    A = T0 @ np.linalg.inv(X)
    if np.linalg.det(A) < 0: A = np.diag([1.0, -1.0]) @ A  # the reflection is a symmetry of both torus lattices
    phi = math.atan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1])  # the rotation closest to A
    xy = np.array([A @ np.array([x, y]) for x, y, _ in cell]); th = np.array([t + phi for _, _, t in cell])
    return xy, th, T0, Ln, A @ C, cosets(M)


def cosets(M):
    """Representatives of Z^2 / M Z^2."""
    m0, m1, m2, m3 = (int(x) for x in M.ravel())
    g, x, y = egcd(m2, m3)
    n = abs(m0 * m3 - m1 * m2)
    return [np.array([i, j], float) for i in range(n // g) for j in range(g)]


def egcd(p, q):
    if q == 0: return (abs(p), 1 if p >= 0 else -1, 0)
    g, x, y = egcd(q, p % q)
    return g, y, x - (p // q) * y


def drop(S, P, beam=4, keep=2):
    """Subsets of P of the pieces that keep the largest pairwise scale small: remove one end of the binding pair."""
    k = len(S)
    states = [(S.max(), frozenset())]
    for _ in range(k - P):
        nxt = {}
        for _, gone in states:
            idx = np.array([i for i in range(k) if i not in gone])
            sub = S[np.ix_(idx, idx)]
            i, j = np.unravel_index(np.argmax(sub), sub.shape)
            for r in {idx[i], idx[j]}:
                g2 = gone | {int(r)}
                if g2 in nxt: continue
                rest = np.array([q for q in range(k) if q not in g2])
                nxt[g2] = S[np.ix_(rest, rest)].max()
        states = sorted(((v, g) for g, v in nxt.items()), key=lambda t: t[0])[:beam]
    return states[:keep]


def spread(k, r):
    """r of k pieces, spread out (pieces in cell order)."""
    return frozenset(int(i) for i in np.linspace(0, k, r, endpoint=False))


def subsets(xy, th, T0, lam, P, full_max=80, N=0):
    """(scale, dropped) choices for P of the pieces; the full pair table only for small tori."""
    k = len(xy)
    if k <= full_max:
        S = pair_scale(N, xy, th, T0)
        return drop(S, P) if k > P else [(S.max(), frozenset())]
    return [(lam, spread(k, k - P) if k > P else frozenset())]


def fits(fam, N, Ps, motifs, top=10, top_big=3, refine_m=3):
    """{P: [(L, info, poses)]} sorted by L, for the square or hexagonal torus."""
    out = {P: [] for P in Ps}
    for motif in motifs:
        name, Cf, cell, grid = motif
        mc = len(cell)
        ranked = {}
        done = {}  # (n, sublattice) -> cell fit, shared by every P that uses it
        for P in Ps:
            lo = math.ceil(P / mc)
            cand = []
            for n in range(lo, lo + 3):
                if n not in ranked: ranked[n] = rank_sublattices(motif, fam, n)
                cand += [(px, n, i, s, M) for i, (px, s, M) in enumerate(ranked[n])]
            cand.sort(key=lambda t: t[0])
            for px, n, i, s, M in cand[:top if P <= 50 else top_big]:
                if (n, i) not in done:
                    xy, th, T0, Ln, C1, reps = place(motif, s, M, fam)
                    lam = cell_scale(N, xy, th, C1)
                    if mc <= refine_m: xy, th, lam = refine_cell(N, xy, th, C1)
                    fx = np.concatenate([xy + C1 @ t for t in reps]); fth = np.tile(th, len(reps))
                    done[(n, i)] = (fx, fth, T0, Ln, lam, (xy, th, C1, M))
                xy, th, T0, Ln, lam, (cxy, cth, C1, _) = done[(n, i)]
                for sc, gone in subsets(xy, th, T0, lam, P, N=N):
                    keep = [q for q in range(len(xy)) if q not in gone]
                    f = (xy[keep] @ np.linalg.inv(T0).T) % 1.0  # fold into the cell
                    poses = [[float(p[0]), float(p[1]), float(t % (2 * math.pi))] for p, t in zip(f @ (sc * T0).T, th[keep])]
                    info = {"motif": name, "s": s, "M": M.ravel().tolist(), "n": n, "kappa": float(kappa(T0 @ np.linalg.inv(Cf(np.array([s]))[0] @ M))), "dropped": len(gone)}
                    spec = {"cell": [[float(x * sc), float(y * sc), float(t)] for (x, y), t in zip(cxy, cth)], "C1": (sc * C1).tolist(), "M": M.ravel().tolist(), "T": (sc * T0).tolist(), "drop": sorted(gone)}
                    out[P].append((float(sc * Ln), info, {"lattice": {"L": float(sc * Ln)}, "poses": poses}, spec))
    for P in Ps: out[P].sort(key=lambda t: t[0])
    return out


def free_fits(N, Ps, motifs):
    """Free tori: n = ceil(P / m) cells of each motif, on its sublattice of index n nearest a square; score sqrt(det)."""
    out = {P: [] for P in Ps}
    for motif in motifs:
        name, Cf, cell, grid = motif
        mc = len(cell)
        dets = np.abs(np.linalg.det(Cf(grid)))
        s = float(grid[int(dets.argmin())])  # the densest slide
        C = Cf(np.array([s]))[0]
        xy0 = np.array([[x, y] for x, y, _ in cell]); th0 = np.array([t for _, _, t in cell])
        lam = cell_scale(N, xy0, th0, C)  # 1 for an exact motif; kept in case it is not
        for P in Ps:
            n = math.ceil(P / mc)
            _, _, M = min(rank_sublattices(motif, "sq", n), key=lambda t: t[0])
            X = reduce(lam * C @ M)
            reps = cosets(M)
            fx = np.concatenate([lam * (xy0 + C @ t) for t in reps]); fth = np.tile(th0, len(reps))
            gone = spread(len(fx), len(fx) - P)
            keep = [q for q in range(len(fx)) if q not in gone]
            f = (fx[keep] @ np.linalg.inv(X).T) % 1.0
            poses = [[float(p[0]), float(p[1]), float(t % (2 * math.pi))] for p, t in zip(f @ X.T, fth[keep])]
            L = math.sqrt(abs(np.linalg.det(X)))
            spec = {"cell": [[float(x * lam), float(y * lam), float(t)] for (x, y), t in zip(xy0, th0)], "C1": (lam * C).tolist(), "M": M.ravel().tolist(), "T": X.tolist(), "drop": sorted(gone)}
            out[P].append((L, {"motif": name, "s": s, "M": M.ravel().tolist(), "n": n, "dropped": len(gone)},
                           {"lattice": {"b1": X[:, 0].tolist(), "b2": X[:, 1].tolist()}, "poses": poses}, spec))
    for P in Ps: out[P].sort(key=lambda t: t[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam", required=True, choices=["sq", "hex", "free"])
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--P", default="1-50")
    ap.add_argument("--records", default=str(Path(__file__).resolve().parents[2] / "data" / "torus"), help="records to use as motifs and to compare with")
    ap.add_argument("--motifs", type=int, default=4, help="densest records with P <= --motif-P used as motifs, per shape")
    ap.add_argument("--motif-P", type=int, default=20)
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spec-only", action="store_true", help="write only the compact fit (spec), not the poses")
    a = ap.parse_args()
    lo, _, hi = a.P.partition("-")
    Ps = list(range(int(lo), int(hi or lo) + 1))
    recs = {}
    for f in Path(a.records).glob(f"*-{a.N}-*.json"):
        r = json.loads(f.read_text())
        if r["N"] == a.N: recs[(r["family"], r["P"])] = (r, f)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    motifs = motifs_for(a.N, recs, a.motif_P, a.motifs, Path(a.out) / "motifs.json")
    res = free_fits(a.N, Ps, motifs) if a.fam == "free" else fits(a.fam, a.N, Ps, motifs)
    for P in Ps:
        rows, seen = [], set()
        for row in res[P]:
            if round(row[0], 9) in seen: continue
            seen.add(round(row[0], 9)); rows.append(row)
            if len(rows) == a.keep: break
        for k, (L, info, cfg, spec) in enumerate(rows):
            d = {"id": f"torus/{a.fam}/{a.N}/{P}", "family": a.fam, "N": a.N, "P": P, "score": L, "fit": info, "spec": spec}
            if not a.spec_only: d["config"] = cfg
            Path(a.out, f"{a.fam}-{a.N}-{P}-{k}.json").write_text(json.dumps(d, separators=(",", ":")))
        rec = recs.get((a.fam, P))
        L = rows[0][0]
        cellA = L * L * (1 if a.fam == "free" else np.linalg.det(TORUS[a.fam]))
        print(f"{a.fam}/{a.N}/{P:<3d} fit {L:.10f} density {P * area(a.N) / cellA:.5f} {rows[0][1]['motif']}"
              + (f"  record {rec[0]['score']:.10f} {'BEATS' if L < rec[0]['score'] * (1 - 1e-9) else ''}" if rec else ""), flush=True)


if __name__ == "__main__":
    main()
