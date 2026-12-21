# Independent restarts of each category's own solver, cold from fresh random seeds (see strength/README.md).
#   python3 strength/restart.py tasks OUT.jsonl [SCALE] [CATS]   8 runs per record, budget = the sweep's budget x SCALE
#   python3 strength/restart.py one TASKS.jsonl LINE OUT.jsonl     run task LINE (0-based), append a result line
#   python3 strength/restart.py better RESULTS.jsonl...           prove runs that beat their record, write them (strength/improved.json)
#   python3 strength/restart.py tally RESULTS.jsonl...            write strength/<cat>.json
#   python3 strength/restart.py report                            histograms and the 15 weakest records
#   python3 strength/restart.py bench                             fixed work (40 repairs), to compare machines
# Torus tasks are written here too; PolyPack's torus search runs them (polypack state/gallery-strength/torus.mts).
# A result carries the packing only when it beats the record by more than 1e-9 relative.
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import importlib.util, json, math, sys, tempfile, time, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS, TOL = 8, 1e-9
SAME = 1e-6  # a run within this of the record (relative) lands in its basin: the solvers stop 1e-8 to 3e-8 apart there
CATS = ["torus", "mixed", "flowers", "ring", "consecutive", "star", "star-free", "reuleaux", "reuleaux-free"]
SURFACES = ("klein", "cylinder", "mobius")  # added 12-19 with symmetric and gravity: pass them by name
ST = [0.3, 0.6, 1.2, 2.5, 5, 7, 11, 15, 20, 27]  # minutes per k of the staircase sweep
HV = [0.5, 1.5, 5, 12, 28, 43]  # halving


def budget(cat, stem, d):
    """Seconds one run of the category's original cold sweep spent on this record."""
    n = int(stem.rsplit("-", 1)[1])
    if cat == "torus": return 45  # the cold arm of the 12-14 torus cloud pass
    if cat in ("flowers", "ring"): return 0 if d.get("trivial") else 10 + 4 * n
    if cat == "consecutive": return 12 if n <= 2 else 27 * n
    if cat.startswith(("star", "reuleaux")): return 6 + 1.8 * n
    if cat in SURFACES or cat == "symmetric": return 60 if n <= 30 else 180  # the n <= 30 sweep, then the n 31-50+ pass
    if cat.startswith("gravity"): return 120
    kind = d.get("set", "one")
    if kind == "staircase": return ST[n - 1] * 60
    if kind == "halving": return HV[n - 1] * 60
    if d.get("unit") == "r1": return 60 + 30 * n
    return 90 if n <= 3 else 300 if n <= 6 else 720


def tasks(out, scale=1.0, cats=CATS):
    lines = []
    for cat in cats:
        for f in sorted((ROOT / "data" / cat).glob("*.json")):
            d = json.loads(f.read_text())
            b = round(budget(cat, f.stem, d) * scale, 1)
            for r in range(RUNS):
                seed = zlib.crc32(f"{cat}/{f.stem}/{r}".encode()) + 7_000_000  # not the sweeps' seeds
                lines.append(json.dumps({"cat": cat, "id": f.stem, "run": r, "seed": seed, "budget": b, "record": d["score"]}))
    Path(out).write_text("\n".join(lines) + "\n")
    print(len(lines), "tasks,", round(sum(json.loads(l)["budget"] for l in lines)), "s of budget")


_mods = {}
def solver(name):
    if name not in _mods:
        spec = importlib.util.spec_from_file_location(f"{name}_solve", ROOT / "problems" / name / "solve.py")
        _mods[name] = importlib.util.module_from_spec(spec); spec.loader.exec_module(_mods[name])
    return _mods[name]


def run(t, path):
    """One cold run; returns the best score (the packing is in `path`)."""
    cat, stem, b, seed = t["cat"], t["id"], t["budget"], t["seed"]
    n = int(stem.rsplit("-", 1)[1])
    if cat == "mixed":
        kind = stem.split("-")[0]  # one, staircase, halving
        unit, shape = ("r1" if "-r1-" in stem else "side"), stem.rsplit("-", 2)[1]
        return solver("mixed").run(shape, n, b / 60, rngseed=seed, path=path, quiet=True, unit=unit, kind=kind)[0]
    if cat == "flowers":
        k = int(stem.split("-")[1]); return solver("flowers").run(k, n, b, rngseed=seed, path=path, quiet=True)[0]
    if cat == "ring":
        k = int(stem.split("-")[1]); return min(v[0] for v in solver("ring").run(k, n, b, rngseed=seed, path=path, quiet=True).values())
    if cat == "consecutive":  # tri-12, sq-12, pent-12, hex-12; tri-circle-12, ...
        c = solver("consecutive"); k = {v: k for k, v in c.PREFIX.items()}[stem.split("-")[0]]
        return c.run(n, b / 60, rngseed=seed, path=path, quiet=True, k=k, box="circle" if "-circle-" in stem else None)
    if cat in SURFACES:
        N = int(stem.split("-")[0]); return solver("surfaces").run(cat, N, n, b, rngseed=seed, path=path, quiet=True)
    if cat == "symmetric" and stem.split("-")[1] == "mixed":  # d<k>-mixed-<c>: c k each of triangles to hexagons
        return solver("symmetric").run_mixed(int(stem[1]), n, b, rngseed=seed, path=path, quiet=True)
    if cat == "symmetric":
        sym, N = stem.split("-")[0], int(stem.split("-")[1]); return solver("symmetric").run(sym, N, n, b, rngseed=seed, path=path, quiet=True)
    if cat.startswith("gravity"):
        k = int(stem.split("-")[0]); return solver("gravity").run(k, n, b / 60, rngseed=seed, path=path, quiet=True, cup=cat == "gravity-cup")
    import numpy as np
    st = solver("star")
    piece = stem.split("-")[0]
    if cat.startswith("star"): box = st.Star(int(stem.split("-")[1]), cat == "star-free")
    else: box = solver("reuleaux").Reuleaux(cat == "reuleaux-free")
    return st.run(st.Pack(piece, n, box), b / 60, path, stem, np.random.default_rng(seed), quiet=True)[0]


def one(tasks_file, line, out):
    t = json.loads(Path(tasks_file).read_text().splitlines()[int(line)])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{t['id']}.json"
        t0 = time.time()
        s = float(run(t, path))
        r = dict(t, score=s, secs=round(time.time() - t0, 1))
        if s < t["record"] * (1 - TOL) and path.exists(): r["packing"] = json.loads(path.read_text())
    with open(out, "a") as f: f.write(json.dumps(r) + "\n")


def load(files):
    res = {}
    for fn in files:
        for l in open(fn):
            if l.strip():
                r = json.loads(l); res.setdefault(r["cat"], {}).setdefault(r["id"], {})[r["run"]] = r  # a rerun of a run replaces it
    return res


VERIFY = {"star-free": "star", "reuleaux-free": "reuleaux", "gravity-cup": "gravity", "klein": "surfaces", "cylinder": "surfaces", "mobius": "surfaces"}


def better(files):
    """Prove the best run that beats its record by more than SAME with the category's verify.py (the next one if that
    fails) and log it in strength/improved.json; it replaces data/<cat>/<id>.json when it is better than what is there
    (torus too, holder jg-claude: those are posted to PolyPack first). Running it again logs the same and writes nothing."""
    import shutil, subprocess
    log = []
    for cat, recs in load(files).items():
        for stem, runs in sorted(recs.items()):
            cands = sorted((r for r in runs.values() if "packing" in r and r["score"] < r["record"] * (1 - SAME)), key=lambda r: r["score"])
            for r in cands:
                with tempfile.TemporaryDirectory() as tmp:
                    f = Path(tmp) / cat / f"{stem}.json"; f.parent.mkdir()
                    cur = json.loads((ROOT / "data" / cat / f"{stem}.json").read_text())
                    if cat == "torus": d = {k: v for k, v in dict(cur, score=r["score"], config=r["packing"], holder="jg-claude", date=time.strftime("%Y-%m-%d")).items() if not k.startswith("exact")}
                    else: d = r["packing"]
                    f.write_text(json.dumps(d, separators=(",", ":")) if cat == "torus" else json.dumps(d, indent=1))
                    p = subprocess.run(["uv", "run", "-q", "--with", "mpmath", "python3", str(ROOT / "problems" / VERIFY.get(cat, cat) / "verify.py"),
                                        *(["--check"] if cat == "torus" else []), str(f)], capture_output=True, text=True)
                    if p.returncode or not p.stdout.startswith("ok"): print("FAILED", cat, stem, r["score"], p.stdout[-200:], p.stderr[-200:]); continue
                    new = float(p.stdout.split("proven at ")[1].split()[0]) if cat == "torus" else json.loads(f.read_text())["score"]
                    if not new < r["record"] * (1 - SAME): print("proved, but not better", cat, stem, new); continue
                    if (r["score"] if cat == "torus" else new) < cur["score"]: shutil.copy(f, ROOT / "data" / cat / f"{stem}.json"); print(cat, stem, r["record"], "->", new)
                    log.append({"cat": cat, "id": stem, "old": r["record"], "new": new, "gain": 1 - new / r["record"], "run": r["run"], "seed": r["seed"]})
                    break
    f = ROOT / "strength" / "improved.json"  # keep the other categories' entries
    cats = set(load(files))
    old = [x for x in json.loads(f.read_text()) if x["cat"] not in cats] if f.exists() else []
    f.write_text(json.dumps(old + log, indent=1) + "\n")


def tally(files):
    """Hits count against the record in data/ now (an improved record counts the restarts that found the new one)."""
    imp = {(x["cat"], x["id"]): x["old"] for x in json.loads((ROOT / "strength" / "improved.json").read_text())} if (ROOT / "strength" / "improved.json").exists() else {}
    for cat, recs in load(files).items():
        out = {}
        for stem, runs in sorted(recs.items()):
            first = next(iter(runs.values()))
            rec = json.loads((ROOT / "data" / cat / f"{stem}.json").read_text())["score"]
            vals = sorted(r["score"] for r in runs.values())
            out[stem] = {"runs": len(vals), "hits": sum(v <= rec * (1 + SAME) for v in vals), "best": vals[0], "budget_s": first["budget"],
                         "improved": (cat, stem) in imp, "record": rec, "hits_1e9": sum(v <= rec * (1 + TOL) for v in vals), "values": vals}
            if (cat, stem) in imp: out[stem]["record_before"] = imp[cat, stem]
        (ROOT / "strength" / f"{cat}.json").write_text(json.dumps(out, indent=1) + "\n")
        print(cat, len(out), "records")


def report():
    """Per category: records, hits histogram, likely (>= 3), weak (<= 1); then the 15 weakest overall."""
    allr = []
    for cat in CATS:
        f = ROOT / "strength" / f"{cat}.json"
        if not f.exists(): continue
        d = json.loads(f.read_text())
        h = [sum(v["hits"] == k for v in d.values()) for k in range(RUNS + 1)]
        print(f"{cat}: {len(d)} records, hits 0..8 {h}, likely {sum(h[3:])}, weak {h[0] + h[1]}")
        for stem, v in d.items():
            vals = v["values"]; med = (vals[(len(vals) - 1) // 2] + vals[len(vals) // 2]) / 2
            allr.append((v["hits"], -(med / v["record"] - 1 if v["record"] else med), cat, stem, v["record"], med))
    print("weakest:")
    for hits, g, cat, stem, rec, med in sorted(allr)[:15]: print(f"  {cat}/{stem}: hits {hits}, record {rec:.9g}, median {med:.9g} (+{-g:.2%})")


def bench():
    import numpy as np
    m = solver("mixed"); prob = m.Prob(m.ns_for(6), "circle"); rng = np.random.default_rng(0)
    t0 = time.time()
    for _ in range(40): z, S = prob.random(rng); prob.repair(z, S * 0.3)
    print(f"bench {time.time() - t0:.2f} s")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "tasks": tasks(a[0], float(a[1]) if len(a) > 1 else 1.0, a[2].split(",") if len(a) > 2 else CATS)
    elif cmd == "one": one(*a)
    elif cmd == "better": better(a)
    elif cmd == "tally": tally(a)
    elif cmd == "bench": bench()
    elif cmd == "report": report()
