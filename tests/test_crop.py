import math

import cv2
import numpy as np
import pytest

from scene import building
from straighten.crop import largest_rectangle, straighten
from straighten.lines import estimate


def test_no_turn_keeps_the_whole_picture():
    assert largest_rectangle(600, 400, 0) == (600.0, 400.0)


@pytest.mark.parametrize("w,h,a", [(600, 400, 10), (400, 600, -20), (500, 500, 25), (1000, 300, 3)])
def test_the_rectangle_fits_and_is_the_largest(w, h, a):
    cw, ch = largest_rectangle(w, h, a)
    assert abs(cw / ch - w / h) < 1e-6
    r = math.radians(abs(a))
    for k, ok in ((1.0, True), (1.01, False)):                # at the limit the corner touches; 1% more leaves it
        x, y = k * cw / 2, k * ch / 2
        inside = x * math.cos(r) + y * math.sin(r) <= w / 2 + 1e-6 and x * math.sin(r) + y * math.cos(r) <= h / 2 + 1e-6
        assert inside == ok


def test_a_tilted_picture_comes_back_level_with_no_empty_corner():
    img = building(500)
    for tilt in (-12.0, 6.0, 20.0):
        m = cv2.getRotationMatrix2D((250, 250), tilt, 1.0)
        tilted = cv2.warpAffine(img, m, (500, 500), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        level = straighten(tilted, tilt)
        assert level.shape[0] < 500 and abs(level.shape[1] / level.shape[0] - 1) < 0.01
        assert abs(estimate(level)) < 0.6


@pytest.mark.parametrize("tilt", [-25.0, -9.0, 4.0, 25.0])
def test_no_empty_corner_is_left(tilt):
    """A white picture turned into a black frame: after straightening and cutting, nothing of the frame is left."""
    white = np.full((300, 450, 3), 255, np.uint8)
    m = cv2.getRotationMatrix2D((225, 150), tilt, 1.0)
    on_black = cv2.warpAffine(white, m, (450, 300), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    level = straighten(on_black, tilt)
    assert level.min() > 200


def test_turning_the_wrong_way_does_not_level_it():
    img = building(500)
    m = cv2.getRotationMatrix2D((250, 250), 8.0, 1.0)
    tilted = cv2.warpAffine(img, m, (500, 500), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    assert abs(estimate(straighten(tilted, -8.0))) > 10


def test_no_crop_keeps_the_size_and_zero_is_a_copy():
    img = building(300)
    assert straighten(img, 5.0, crop=False).shape == img.shape
    out = straighten(img, 0.0)
    assert np.array_equal(out, img) and out is not img
