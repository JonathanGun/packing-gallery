# Check data/classic: every pair has n = 1..100 apart from the gaps pairs.json names, densities agree with the stored
# sizes and stay <= 1, and known cases have their known density.   python3 problems/classic/check.py
import json, math, glob

D = "data/classic"
pairs = json.load(open(f"{D}/pairs.json"))
recs = {(d["N"], d["M"], d["n"]): d for d in map(lambda f: json.load(open(f)), glob.glob(f"{D}/*-*-*.json"))}
area = lambda K, s=1: math.pi * s * s / 4 if K == 0 else K * s * s / (4 * math.tan(math.pi / K))
assert len(pairs) == 25
for p in pairs:
    N, M = p["N"], p["M"]
    have = {n for (a, b, n) in recs if (a, b) == (N, M)}
    assert all(g["score"] and g["holder"] and g["status"] for g in p["gaps"]), (N, M)
    assert have == set(range(1, 101)) - {g["n"] for g in p["gaps"]} and p["fetched"] == len(have), (N, M)
for (N, M, n), d in recs.items():
    dens = n * area(N) / area(M, d["container"]["size"])
    assert abs(dens - d["density"]) < 1e-12 and d["density"] <= 1 + 1e-9, (N, M, n, d["density"])
    assert len(d["pieces"]) == n and d["holder"], (N, M, n)
known = {(0, 4, 1): math.pi / 4, (0, 0, 1): 1, (0, 0, 7): 7 / 9, (0, 4, 4): math.pi / 4, (4, 4, 1): 1, (4, 4, 4): 1,
         (4, 4, 2): 1 / 2, (4, 4, 100): 1, (3, 3, 4): 1, (3, 3, 9): 1, (3, 6, 6): 1, (5, 5, 1): 1, (6, 6, 1): 1}
for k, v in known.items(): assert abs(recs[k]["density"] - v) < 1e-9, (k, recs[k]["density"], v)
print(f"ok: {len(recs)} records, {sum(len(p['gaps']) for p in pairs)} gaps, max density {max(d['density'] for d in recs.values())}")
