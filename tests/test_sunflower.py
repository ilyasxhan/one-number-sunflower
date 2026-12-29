import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sunflower as sf

SOURCE = (ROOT / "sunflower.py").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def restore_angle():
    yield
    sf.ANGLE = 137.5


def closest_gaps(p):
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return d.min(1)


def test_shapes():
    assert sf.seeds().shape == (800, 3)
    assert sf.petal(0, 24, 9).shape == (24, 9, 3)
    assert sf.leaf(0, 20, 7).shape == (20, 7, 3)
    assert sf.stem(30, 8).shape == (30, 8, 3)


def test_137_packs_worse_than_137_5():
    good = np.median(closest_gaps(sf.seeds()))
    sf.ANGLE = 137.0
    assert np.median(closest_gaps(sf.seeds())) < 0.85 * good


def test_every_part_follows_the_number():
    before = sf.seeds(), sf.petal(5), sf.leaf(1)
    sf.ANGLE = 137.0
    for a, b in zip(before, (sf.seeds(), sf.petal(5), sf.leaf(1))):
        assert not np.allclose(a, b)


@pytest.mark.parametrize("angle", [0, 360, -137.5, 90, 137.0])
def test_any_angle_draws_without_a_window(angle, tmp_path):
    sf.ANGLE = angle
    out = tmp_path / "flower.png"
    sf.draw(out)
    assert out.stat().st_size > 5000


def test_lines_fit_the_screen_and_imports_are_small():
    assert max(map(len, SOURCE.splitlines())) <= 44
    names = re.findall(r"^\s*(?:import|from) (\w+)", SOURCE, re.M)
    assert set(names) <= {"numpy", "PIL"}
