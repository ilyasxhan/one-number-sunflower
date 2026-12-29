import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from film import panel
from film.scene import SOURCE


def test_shown_lines_are_the_real_lines():
    real = SOURCE.splitlines()
    for number, line in panel.visible_lines("def petal", 10):
        assert real[number - 1] == line


def test_only_the_angle_is_swapped():
    real = SOURCE.splitlines()
    shown = panel.visible_lines("ANGLE", 10, 137.0)
    assert shown[0][1] == "ANGLE = 137.0"
    assert all(real[n - 1] == line for n, line in shown[1:])


def test_missing_line_is_refused():
    with pytest.raises(ValueError):
        panel.visible_lines("def not_in_file", 3)


def test_longest_line_stays_inside_the_margin():
    font = panel.ImageFont.truetype(panel.FONTS + "consola.ttf", panel.SIZE)
    longest = max(SOURCE.splitlines(), key=len)
    assert panel.LEFT + font.getlength(longest) <= 1020
