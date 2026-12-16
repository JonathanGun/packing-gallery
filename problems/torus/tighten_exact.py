# Torus records: tighten onto the active contacts (periodic copies included, L free), snap and prove; writes the exact
# fields into the record on a pass. Uses problems/common/tighten.py (tighten, snap) and verify_exact.py (prove).
#   uv run -q --with sympy --with mpmath --with numpy --with scipy python3 problems/torus/tighten_exact.py [--seconds N] [--below] data/torus/*.json
import importlib.util, json, math, signal, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
T = _load("tighten", ROOT / "problems/common/tighten.py")
ve = T.ve


class Torus:
    """The tighten problem: centres in lattice coordinates (u, v) of the cell of side L, piece 0 at the origin, minimise L."""
    def __init__(self, d):
        self.d, N, self.hex = d, d["N"], d["family"] == "hex"
        P, self.ang = ve.params(d, "torus")
        self.V0, self.fixed = dict(P), {"p0x", "p0y"}
        self.keys = list(P); self.free = [k for k in self.keys if k not in self.fixed]
        self.f, self.fk = (lambda V: V["L"]), ["L"]
        self.N, self.m = N, len(d["config"]["poses"])
        self.R = (lambda: 1 / (2 * T.B.sin(T.PI() / N))) if N else (lambda: T.Q(0))
        self.L = 1 / (2 * math.sin(math.pi / N)) if N else 0.5
        self.ks = {N} if N else set()

    def body(self, i, a=0, b=0):
        N, hx = self.N, self.hex
        def verts(V):
            u, v, L = V[f"p{i}x"] + a, V[f"p{i}y"] + b, V["L"]
            x, y = ((u + v / 2) * L, v * L * T.B.sqrt(3) / 2) if hx else (u * L, v * L)
            if not N: return [(x, y)]
            r, c, s = self.R(), T.B.cos(V[f"p{i}t"]), T.B.sin(V[f"p{i}t"])
            return [(x + r * (c * cj - s * sj), y + r * (s * cj + c * sj)) for cj, sj in T.unit_dirs(N)]
        keys = [f"p{i}x", f"p{i}y"] + ([f"p{i}t"] if N else []) + ["L"]
        return T.Body(keys, verts, N, 0.0 if N else 0.5)

    def cons(self, V, thr):
        b0, T.B = T.B, math
        try:
            Vf = {k: float(v) for k, v in V.items()}
            L, reach = Vf["L"], 2 * self.L + thr
            cell = lambda i: (Vf[f"p{i}x"], Vf[f"p{i}y"])
            k = math.ceil(reach / (L * (math.sqrt(3) / 2 if self.hex else 1))) + 1
            out = []
            for i in range(self.m):
                for j in range(i, self.m):
                    for a in range(-k, k + 1):
                        for b in range(-k, k + 1):
                            if i == j and (a, b) <= (0, 0): continue
                            du, dv = cell(j)[0] + a - cell(i)[0], cell(j)[1] + b - cell(i)[1]
                            dx, dy = ((du + dv / 2) * L, dv * L * math.sqrt(3) / 2) if self.hex else (du * L, dv * L)
                            if math.hypot(dx, dy) > reach: continue
                            out += T.Model.pair(None, self.body(i), self.body(j, a, b), Vf, thr)
            return out
        finally: T.B = b0


def lower(d, S, exact, hexa):
    """A closed form below the score: the record becomes the proven packing at that L (poses from the closed forms)."""
    L = float(ve.fl(exact)); out = []
    for i in range(len(d["config"]["poses"])):
        u, v = (float(ve.fl(S[f"p{i}x"])) % 1, float(ve.fl(S[f"p{i}y"])) % 1)
        out.append([(u + v / 2) * L if hexa else u * L, v * L * math.sqrt(3) / 2 if hexa else v * L, float(ve.fl(S.get(f"p{i}t", 0)))])
    d["config"] = {**d["config"], "lattice": {**d["config"]["lattice"], "L": L}, "poses": out}
    d["score"], d["date"] = L, __import__("datetime").date.today().isoformat()


def run(path, below=False):
    path = Path(path); d = json.loads(path.read_text())
    if "exact" in d: return "already exact"
    M = Torus(d)
    Vf, why = T.slp(M)
    if Vf is None: return f"tighten failed: {why}"
    for tol in (1e-3, 1e-5, 1e-8):  # a pin on a fold (L flat to first order in it) can land above the minimum: refuse that
        V, pins = T.newton(M, Vf, tol * M.L)
        if V is not None and float(V["L"]) <= Vf["L"] + 1e-12 * Vf["L"]: break
    else: return f"no Newton point at L {Vf['L']:.12f}"
    T.B = T.mpmath
    Lt = float(V["L"])
    S, loose = T.snap(M, V, pins)
    if S is None: return f"L {Lt:.12f}: no closed form for {loose}"
    try: exact = ve.prove(d, "torus", S)
    except (AssertionError, ArithmeticError) as e: return f"L {Lt:.12f}: proof failed: {str(e)[:60]}"
    if below and float(exact) < d["score"] - 1e-9 * d["score"]: lower(d, S, exact, M.hex)
    if abs(float(exact) - d["score"]) > 1e-9 * d["score"]:
        return f"exact {exact} = {float(exact):.12f} differs from the score {d['score']:.12f}: not stored"
    d.update(exact=str(exact), exact_config={k: str(v) for k, v in S.items()}, exact_floats=ve.exact_floats(d, "torus", S, exact))
    path.write_text(json.dumps(d, separators=(",", ":")))
    return f"exact {exact}" + (f" (loose {loose})" if loose else "")


if __name__ == "__main__":
    args = sys.argv[1:]
    secs = int(args.pop(args.index("--seconds") + 1)) if "--seconds" in args else 0
    if "--seconds" in args: args.remove("--seconds")
    below = "--below" in args  # store a closed form under the score as a new, tighter packing
    if below: args.remove("--below")
    def timeout(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, timeout)
    for f in args:
        signal.alarm(secs)
        try: out = run(f, below)
        except TimeoutError: out = f"gave up after {secs} s"
        except Exception as e: out = f"error {type(e).__name__}: {str(e)[:100]}"
        signal.alarm(0)
        print(f, out, flush=True)
