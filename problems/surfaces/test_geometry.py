import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parent))
from geometry import image, offsets, verts


def test_mirror_vertex_sets():
    for N in (3, 4, 5, 7, 8):
        for s in ("klein", "mobius"):
            a, b = (0, 1) if s == "klein" else (1, 0)
            x, y, t = image(s, 5.0, 1.3, 2.1, 0.37, a, b)
            V = verts(N, 1.3, 2.1, 0.37)
            want = [(-u, v + 5.0) for u, v in V] if s == "klein" else [(u + 5.0, 5.0 - v) for u, v in V]
            r = lambda P: sorted((round(px, 9), round(py, 9)) for px, py in P)
            assert r(verts(N, x, y, t)) == r(want), (s, N)


def test_glide_twice_is_translation():
    assert image("klein", 3.0, 0.4, 0.7, 0.2, 0, 2) == pytest.approx((0.4, 6.7, 0.2))
    assert image("mobius", 3.0, 0.4, 0.7, 0.2, 2, 0) == pytest.approx((6.4, 0.7, 0.2))


def test_offsets_cover_reach():
    k = offsets("klein", 1.5, 1.0)
    assert (0, 0) in k and (2, -2) in k and all(abs(a) <= 3 and abs(b) <= 3 for a, b in k)
    assert all(b == 0 for _, b in offsets("mobius", 1.5, 1.0))
