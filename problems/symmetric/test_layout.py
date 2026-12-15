import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from solve import layout, Symmetric


def test_layout():
    assert layout("c3", 4, 5) is None and layout("c2", 3, 5) is None
    assert layout("c2", 4, 5) == (2, True, 0) and layout("c3", 3, 7) == (2, True, 0)
    assert layout("c4", 4, 8) == (2, False, 0) and layout("c3", 4, 4) is None  # a centre square is not 3-fold
    assert layout("m", 3, 5, axis=1) == (2, False, 1) and layout("m", 3, 5, axis=2) is None  # parity
    assert layout("c2", 3, 1) is None and layout("c2", 4, 1) == (0, True, 0)


def vset(prob, zm):
    wx, wy, _, _ = prob.verts(zm)
    return sorted((round(x, 8) + 0.0, round(y, 8) + 0.0) for x, y in zip(wx, wy))


def test_expanded_is_symmetric():
    rng = np.random.default_rng(3)
    for sym, n, axis in (("m", 5, 1), ("c3", 7, 0), ("c4", 9, 0)):
        prob = Symmetric(sym, 4 if sym != "c3" else 3, n, axis)
        z, S = prob.random(rng)
        zm = prob.full(z)
        m = prob.m
        if sym == "m": img = np.concatenate([-zm[:m], zm[m:2 * m], -zm[2 * m:3 * m], zm[3 * m:]])
        else:
            k = int(sym[1]); c, s = math.cos(2 * math.pi / k), math.sin(2 * math.pi / k)
            img = np.concatenate([c * zm[:m] - s * zm[m:2 * m], s * zm[:m] + c * zm[m:2 * m], zm[2 * m:3 * m] + 2 * math.pi / k, zm[3 * m:]])
        assert vset(prob, zm) == vset(prob, img), sym
        assert prob.m == n


def test_finalize_marks_verified(tmp_path):
    import json, subprocess, tempfile
    from solve import run
    f = tmp_path / "c4-4-4.json"
    run("c4", 4, 4, 3, rngseed=0, path=f, quiet=True)
    subprocess.run([sys.executable, str(Path(__file__).parent / "verify.py"), str(f)], check=True, capture_output=True)
    assert json.loads(f.read_text())["verified"] is True
