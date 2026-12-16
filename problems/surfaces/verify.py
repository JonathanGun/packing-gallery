# Prove a Klein bottle or Moebius strip packing with interval arithmetic: no two pieces overlap, across the glued
# (and flipped) edges too, and on the Moebius strip every vertex is between the walls y = 0 and y = L.
#   uv run -q --with mpmath python3 problems/surfaces/verify.py [--check] data/klein/*.json data/mobius/*.json
# As problems/torus/verify.py: the proof is at the cell scaled by s = L' / L, L' = L (1 + 1e-9) rounded up at 1e-9;
# scaling about the origin commutes with the glide maps, so a copy of the scaled packing is the scaled copy.
# For every pair i <= j and every cell (a, b) of geometry.offsets (not (0, 0) when i = j), with D the scaled centre
# offset of the copy of j: |D| >= 2R, or a float edge normal u and c with u.w <= c for i and u.w >= c for the copy.
import importlib.util, json, math, sys
from multiprocessing import Pool
from pathlib import Path
from mpmath import iv
sys.path.insert(0, str(Path(__file__).parent))
from geometry import image, offsets, SURFACES, WALLED
_t = importlib.util.spec_from_file_location("torus_verify", Path(__file__).parents[1] / "torus" / "verify.py")
_torus = importlib.util.module_from_spec(_t); _t.loader.exec_module(_torus)
bound, float_axis = _torus.bound, _torus.float_axis

iv.dps = 30


def check(d):
    """Raise unless the packing is proven at the stretched cell; return the proven bound L'."""
    surf, N, n, L, poses = d["surface"], d["N"], d["n"], d["score"], d["config"]["poses"]
    assert surf in SURFACES and (N == 0 or N >= 3) and len(poses) == n, (surf, N, n, len(poses))
    for x, y, _ in poses: assert 0 <= x <= L and 0 <= y <= L, f"centre ({x}, {y}) outside the cell"
    Lp = bound(L)
    s, Li = iv.mpf(Lp) / iv.mpf(L), iv.mpf(L)
    if N == 0:  # disks of diameter 1: centres 1 apart from every copy, 1/2 from the walls
        for x, y, _ in poses:
            w = s * iv.mpf(y)
            assert surf not in WALLED or ((w - 0.5).a >= 0 and (w + 0.5).b <= iv.mpf(Lp).a), f"disk ({x}, {y}) past a wall"
        for i in range(n):
            for j in range(i, n):
                for a, b in offsets(surf, 1.0, L):
                    if i == j and (a, b) == (0, 0): continue
                    x, y, _ = image(surf, Li, iv.mpf(poses[j][0]), iv.mpf(poses[j][1]), iv.mpf(0), a, b, pi=iv.pi)
                    Dx, Dy = s * (x - iv.mpf(poses[i][0])), s * (y - iv.mpf(poses[i][1]))
                    assert (Dx * Dx + Dy * Dy).a >= 1, f"disks {i}, {j} + ({a}, {b}) not proven apart"
        return Lp
    R = 1 / (2 * iv.sin(iv.pi / N))
    vo = lambda t: [(R * iv.cos(t + iv.pi / 2 + 2 * iv.pi * k / N), R * iv.sin(t + iv.pi / 2 + 2 * iv.pi * k / N)) for k in range(N)]
    offs = [vo(iv.mpf(t)) for _, _, t in poses]
    if surf in WALLED:
        for (x, y, _), o in zip(poses, offs):
            for _, wy in o:
                w = s * iv.mpf(y) + wy
                assert w.a >= 0 and w.b <= iv.mpf(Lp).a, f"vertex of ({x}, {y}) past a wall"
    reach2 = (2 * R) ** 2
    cells = offsets(surf, 2 * float(R.mid), L)
    for i in range(n):
        for j in range(i, n):
            for a, b in cells:
                if i == j and (a, b) == (0, 0): continue
                x, y, t = image(surf, Li, iv.mpf(poses[j][0]), iv.mpf(poses[j][1]), iv.mpf(poses[j][2]), a, b, pi=iv.pi)
                Dx, Dy = s * (x - iv.mpf(poses[i][0])), s * (y - iv.mpf(poses[i][1]))
                if (Dx * Dx + Dy * Dy).a >= reach2.b: continue
                oj = vo(t)
                fi = [(float(u.mid), float(v.mid)) for u, v in offs[i]]
                fx, fy = float(Dx.mid), float(Dy.mid)
                gap, ux, uy, c = float_axis(fi, [(float(u.mid) + fx, float(v.mid) + fy) for u, v in oj])
                ux, uy, c = iv.mpf(ux), iv.mpf(uy), iv.mpf(c)
                for wx, wy in offs[i]:
                    assert (ux * wx + uy * wy - c).b <= 0, f"pieces {i}, {j} + ({a}, {b}) not separated (gap {gap:.2e})"
                for wx, wy in oj:
                    assert (ux * (wx + Dx) + uy * (wy + Dy) - c).a >= 0, f"pieces {i}, {j} + ({a}, {b}) not separated (gap {gap:.2e})"
    return Lp


def run(f, write=False):
    """Prove one file; with write, mark it verified (the gallery shows verified records only)."""
    try:
        d = json.loads(Path(f).read_text())
        ub = check(d)
        if write and not d.get("verified"): d["verified"] = True; Path(f).write_text(json.dumps(d))
        return True, f"ok  {Path(f).name}  {d['score']:.12f}  proven at {ub:.12f}"
    except AssertionError as e:
        return False, f"BAD {Path(f).name}: {e}"

if __name__ == "__main__":
    files = [a for a in sys.argv[1:] if a != "--check"]  # --check proves only; without it, proven files are marked verified
    with Pool() as pool:
        results = pool.starmap(run, [(f, "--check" not in sys.argv) for f in files], chunksize=4)
    for _, line in results: print(line)
    bad = sum(not ok for ok, _ in results)
    print(f"{len(files) - bad} ok, {bad} bad")
    sys.exit(1 if bad else 0)
