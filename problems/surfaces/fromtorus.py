# Square-torus records that are mirror-symmetric (about a vertical or, after swapping x and y, a horizontal line)
# are Klein-bottle packings of the same L: the glide (x, y) -> (-x, y + L) then maps the packing onto itself.
# usage: python3 problems/surfaces/fromtorus.py GALLERY_DATA   (writes data/klein/N-n.json where tighter and proven)
import json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from verify import check

TOL = 1e-6


def mirrors(N, L, P):
    """Shifts c with P invariant under x -> c - x (mod L): candidates from one piece, kept if every piece has a partner."""
    w = lambda d, m: abs((d + m / 2) % m - m / 2)
    ok = lambda c: all(any(w(c - xi - xj, L) < TOL and w(yi - yj, L) < TOL and w(ti + tj, 2 * math.pi / N) < TOL
                           for xj, yj, tj in P) for xi, yi, ti in P)
    x0, y0, t0 = P[0]
    cs = {round((x0 + xj) % L, 9) for xj, yj, tj in P if w(y0 - yj, L) < TOL and w(t0 + tj, 2 * math.pi / N) < TOL}
    return [c for c in cs if ok(c)]


def main(G):
    G, won = Path(G), 0
    for f in sorted((G / "torus").glob("sq-*.json")):
        t = json.loads(f.read_text()); N, n, L = t["N"], t["P"], t["score"]
        k = G / "klein" / f"{N}-{n}.json"
        if not k.exists() or L >= json.loads(k.read_text())["score"] * (1 - 1e-9): continue
        P = t["config"]["poses"]
        for P2 in (P, [(y, x, -th - math.pi / 2) for x, y, th in P]):
            for c in mirrors(N, L, P2):
                poses = [[(x - c / 2) % L, y % L, (th % (2 * math.pi / N))] for x, y, th in P2]
                rec = {"surface": "klein", "N": N, "n": n, "score": L, "config": {"poses": poses}}
                try: check(rec)
                except AssertionError: continue
                old = json.loads(k.read_text())
                rec.update({k_: old[k_] for k_ in old if k_ not in rec and k_ not in ("verified", "from", "construction")})
                rec.update({"holder": "Jonathan Gunawan", "date": "2026-12-16", "construction": f"square torus {f.stem}, mirror"})
                print(f"klein {N}-{n}: {old['score']:.6f} -> {L:.6f}"); k.write_text(json.dumps(rec)); won += 1
                break
            else: continue
            break
    print(won, "tighter")


if __name__ == "__main__":
    main(sys.argv[1])
