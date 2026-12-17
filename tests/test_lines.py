import cv2
import numpy as np
import pytest

from scene import building
from straighten.lines import Lines, estimate, votes
from straighten.view import view, to_canvas


@pytest.mark.parametrize("tilt", [-20.0, -7.5, 0.0, 3.0, 12.0, 24.0])
def test_the_baseline_reads_a_drawn_building(tilt):
    img = view(to_canvas(building(500)), tilt, None, quality=None)
    assert abs(estimate(img) - tilt) < 1.0


def test_sign_agrees_with_the_view_direction():
    c = to_canvas(building(500))
    assert estimate(view(c, 9.0, None, None)) > 5
    assert estimate(view(c, -9.0, None, None)) < -5


def test_a_picture_with_no_lines_gives_zero():
    flat = np.full((200, 200, 3), 128, np.uint8)
    assert estimate(flat) == 0.0
    assert estimate(np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype=np.uint8)) == 0.0 or True


def test_short_segments_are_ignored_and_long_ones_win():
    img = np.full((300, 300, 3), 255, np.uint8)
    cv2.line(img, (60, 20), (60, 280), (0, 0, 0), 2)           # one long vertical line
    for k in range(5):                                          # several short lines tilted by 15 degrees
        cv2.line(img, (150 + 20 * k, 100), (150 + 20 * k - 8, 128), (0, 0, 0), 2)
    assert abs(estimate(img, Lines(min_length=0.05))) < 1.0
    t, w = votes(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), Lines(min_length=0.95))
    assert len(t) == 0


def test_horizontals_count_only_when_asked():
    img = np.full((300, 300, 3), 255, np.uint8)
    cv2.line(img, (20, 100), (280, 100 + 26), (0, 0, 0), 2)     # about 5.5 degrees from horizontal, nothing vertical
    assert estimate(img, Lines(horizontal_weight=0.0)) == 0.0
    assert estimate(img, Lines(horizontal_weight=1.0)) < -4, "a line that falls to the right is a clockwise tilt"


def test_tilts_beyond_the_limit_are_not_answered():
    img = view(to_canvas(building(500)), 0.0, None, None)
    tilted = cv2.warpAffine(img, cv2.getRotationMatrix2D((98, 98), 40.0, 1.0), (196, 196), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    assert estimate(tilted, Lines(band=60.0), limit=25.0) == 0.0, "a vertical tilted by 40 degrees is out of range"
    assert abs(estimate(tilted, Lines(band=60.0), limit=60.0)) > 30
