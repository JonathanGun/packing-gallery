# L can only grow with the piece count: a packing of m > n pieces minus m - n pieces packs n. Where a series breaks that,
# the n record becomes the smaller m record with its last m - n pieces dropped (same L, unverified until the checker runs).
#   python3 problems/common/monotone.py data/klein data/mobius data/torus
import json, sys
from collections import defaultdict
from datetime import date
from pathlib import Path

def fill(folder):
    S, out = defaultdict(dict), []
    for f in Path(folder).glob("*.json"):
        d = json.loads(f.read_text()); S[(d.get("family"), d["N"])][d.get("n", d.get("P"))] = (f, d)
    for s in S.values():
        for n in sorted(s, reverse=True):
            f, d = s[n]
            m = min((k for k in s if k > n), key=lambda k: s[k][1]["score"], default=None)
            if m is None or not s[m][1]["score"] < d["score"] * (1 - 1e-9): continue
            r = {k: v for k, v in s[m][1].items() if not k.startswith("exact") and k not in ("verified", "trivial")}
            r["config"] = {**r["config"], "poses": r["config"]["poses"][:n]}
            r.update({"n" if "n" in d else "P": n, "id": d["id"], "holder": "Jonathan Gunawan" if "surface" in d else "jg-claude",
                      "date": date.today().isoformat(), "from": m})
            f.write_text(json.dumps(r)); s[n] = (f, r); out.append((f.name, d["score"], r["score"], m))
    return out

if __name__ == "__main__":
    for folder in sys.argv[1:]:
        o = fill(folder); print(folder, len(o), "filled", [(a, round(b, 6), round(c, 6), m) for a, b, c, m in o][:40])
