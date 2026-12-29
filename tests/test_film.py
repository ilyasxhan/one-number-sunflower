import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from film import timeline as T
from film.frame import frame
from film.panel import visible_lines
from film.scene import SOURCE


def test_every_typed_line_is_in_the_file():
    real = SOURCE.splitlines()
    for _, first, count, _, _ in T.BLOCKS:
        for number, line in visible_lines(first, count):
            assert real[number - 1] == line


def test_the_number_on_screen_matches_the_flower():
    for t in (0, 12, T.EDIT_A, 19.5, 23.9):
        assert T.angle_text(t) == "137.5" and T.angle(t) == pytest.approx(137.5)
    assert T.angle_text(16) == "137.0" and T.angle(16) == pytest.approx(137.0)


def test_the_number_changes_before_the_flower_does():
    assert T.angle_text(T.BREAK0) == "137.0" and T.angle(T.BREAK0) == 137.5
    assert T.angle_text(T.HEAL0) == "137.5" and T.angle(T.HEAL0) == pytest.approx(137.0)


def test_film_loops_without_a_jump():
    a = np.asarray(frame(0, .25, 1, .4), float)
    b = np.asarray(frame(T.END - 1 / 60, .25, 1, .4), float)
    assert np.abs(a - b).mean() < 1.0


def test_captions_do_not_overlap():
    for (_, end, _), (start, _, _) in zip(T.CAPTIONS, T.CAPTIONS[1:]):
        assert end <= start


def test_code_does_not_blink_when_it_lifts_off():
    before = np.asarray(frame(T.LIFT - 1 / 60, .5, 1, .4), float)[:, 60:]
    after = np.asarray(frame(T.LIFT + 1 / 60, .5, 1, .4), float)[:, 60:]
    ink = lambda p: (p[70:540].max(-1) > 110).sum()
    assert ink(after) > .75 * ink(before)
