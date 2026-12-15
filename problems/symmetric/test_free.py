import importlib.util, math, sys
from pathlib import Path
import pytest
ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from solve import free_record

_b = importlib.util.spec_from_file_location("build", ROOT / "build.py")
build = importlib.util.module_from_spec(_b); _b.loader.exec_module(build)


def test_free_is_the_true_diameter():  # literature records keep Friedman's truncated value in "score" (1.154)
    assert free_record(3, 1) == pytest.approx(2 / math.sqrt(3), abs=1e-9)
    assert build.free_circle(3, 1) == pytest.approx(2 / math.sqrt(3), abs=1e-9)
    assert abs(build.sym_gap({"N": 3, "n": 1, "score": 2 / math.sqrt(3)})) < 1e-9
