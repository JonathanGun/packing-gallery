import importlib.util, math, sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parent))
from verify import check

_t = importlib.util.spec_from_file_location("torus_verify", Path(__file__).parents[1] / "torus" / "verify.py")
torus = importlib.util.module_from_spec(_t); _t.loader.exec_module(torus)
Q = math.pi / 4  # axis-aligned square (theta = 0 is a diamond)
sq = lambda s, L, poses: {"surface": s, "N": 4, "n": len(poses), "score": L, "config": {"poses": poses}}


def test_unit_square_fits_exactly():
    assert check(sq("klein", 1.0, [[0.5, 0.5, Q]])) >= 1.0
    with pytest.raises(AssertionError): check(sq("klein", 0.999, [[0.5, 0.5, Q]]))


def test_grid_k2_on_both():
    g = [[0.5 + i, 0.5 + j, Q] for i in range(2) for j in range(2)]
    check(sq("klein", 2.0, g)); check(sq("mobius", 2.0, g))


def test_flip_seam_rejects_torus_only_packing():
    poses = [[0.5, 1.6, Q], [1.5, 0.5, Q]]  # fine on the 2 x 2 torus; the glide puts a copy of B at (0.5, 2.5) over A
    torus.check({"family": "sq", "N": 4, "P": 2, "score": 2.0, "config": {"poses": poses}})
    with pytest.raises(AssertionError): check(sq("klein", 2.0, poses))


def test_mobius_wall():
    with pytest.raises(AssertionError): check(sq("mobius", 3.0, [[1.5, 0.4, Q]]))


def test_single_triangle_mobius():
    # one triangle meets its own flipped copies across the seam
    L = 2.0
    ok = {"surface": "mobius", "N": 3, "n": 1, "score": L, "config": {"poses": [[1.0, 1.0, 0.0]]}}
    check(ok)


def test_finalize_marks_verified(tmp_path):
    import json, subprocess
    f = tmp_path / "4-1.json"; f.write_text(json.dumps(sq("klein", 1.0, [[0.5, 0.5, Q]])))
    subprocess.run([sys.executable, str(Path(__file__).parent / "verify.py"), str(f)], check=True, capture_output=True)
    assert json.loads(f.read_text())["verified"] is True


disks = lambda s, L, xy: {"surface": s, "N": 0, "n": len(xy), "score": L, "config": {"poses": [[x, y, 0.0] for x, y in xy]}}


def test_disks_touching_and_overlapping():
    check(disks("cylinder", 1.0, [[0.5, 0.5]]))  # touches both walls and its own copies
    check(disks("klein", 1.0, [[0.3, 0.7]]))
    with pytest.raises(AssertionError): check(disks("cylinder", 0.999, [[0.5, 0.5]]))
    with pytest.raises(AssertionError): check(disks("klein", 2.0, [[0.5, 0.5], [1.49, 0.5]]))


def test_cylinder_has_no_flip():
    poses = [[0.5, 1.5, Q], [1.5, 0.5, Q]]
    check(sq("cylinder", 2.0, poses))  # the Klein bottle rejects it (test_flip_seam_rejects_torus_only_packing)
