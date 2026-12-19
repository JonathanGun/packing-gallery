# Monotone fill for rotational symmetry: an n record is never worse than a larger m record of the same symmetry with whole
# orbits (and, when m has one, the centre piece) dropped: the rest keeps its symmetry and its circle. n descending, so a
# filled record can feed a smaller n. Written unverified, exact fields dropped; verify.py and verify_exact.py run after.
#   python3 problems/symmetric/fill.py
import collections, json, math
from datetime import date
from pathlib import Path
D = Path(__file__).parents[2] / "data" / "symmetric"
recs = collections.defaultdict(dict)
for f in D.glob("c*.json"): d = json.loads(f.read_text()); recs[(d["sym"], d["N"])][d["n"]] = d

def orbits(d, K):
    """Index lists of the pieces' orbits under rotation by 2 pi / K about the origin; the centre piece alone."""
    ps, a = d["pieces"], 2 * math.pi / K; c, s = math.cos(a), math.sin(a); left, out = set(range(len(ps))), []
    while left:
        i = min(left, key=lambda i: -math.hypot(ps[i][1], ps[i][2])); orb, x, y = [i], ps[i][1], ps[i][2]
        for _ in range(K - 1):
            x, y = c * x - s * y, s * x + c * y; j = min(left, key=lambda j: math.hypot(ps[j][1] - x, ps[j][2] - y))
            if j not in orb and math.hypot(ps[j][1] - x, ps[j][2] - y) < 1e-6: orb.append(j)
        left -= set(orb); out.append(orb)
    return out  # outermost first

def drop(d, K, n):
    """d with whole orbits (and the centre if needed) removed down to n pieces, or None."""
    O = orbits(d, K); cen = [o for o in O if len(o) == 1 and math.hypot(*d["pieces"][o[0]][1:3]) < 1e-6]; full = [o for o in O if len(o) == K]
    r = len(d["pieces"]) - n; gone = []
    if r % K: gone += cen[0] if cen and (r - 1) % K == 0 else [None]; r -= 1
    if None in gone or r // K > len(full): return None
    for o in full[: r // K]: gone += o
    keep = [i for i in range(len(d["pieces"])) if i not in set(gone)]; idx = {i: k for k, i in enumerate(keep)}
    e = {k: v for k, v in d.items() if not k.startswith("exact")}
    e.update(n=n, pieces=[d["pieces"][i] for i in keep], lines=[[idx[i], idx[j], p, c] for i, j, p, c in d["lines"] if i in idx and j in idx],
             verified=False, date=str(date.today()), problem=d["problem"].replace(f" {len(d['pieces'])} ", f" {n} ", 1))
    return e if len(e["pieces"]) == n else None

out = []
for (sym, N), S in recs.items():
    K = int(sym[1:])
    for n in sorted(S, reverse=True):
        src = [m for m in S if m > n and ((m - n) % K == 0 or (m % K == 1 and (m - 1 - n) % K == 0))]
        if not src: continue
        m = min(src, key=lambda m: S[m]["score"])
        if S[m]["score"] >= S[n]["score"] * (1 - 1e-9): continue
        e = drop(S[m], K, n)
        if e is None: continue
        e["free"] = S[n].get("free"); out.append((f"{sym}-{N}-{n}", S[n]["score"], e["score"], m)); S[n] = e
        (D / f"{sym}-{N}-{n}.json").write_text(json.dumps(e))
print(len(out), "filled"); [print(*o) for o in sorted(out, key=lambda o: o[2] / o[1])[:10]]
