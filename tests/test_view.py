import cv2
import numpy as np
import pytest

from scene import building, noise
from straighten.view import CANVAS, SIZE, has_border, to_canvas, to_input, view


def test_the_canvas_is_square_and_centred():
    wide = np.zeros((300, 600, 3), np.uint8)
    wide[:, 150:450] = 255                                   # the centre square is white, the sides are black
    c = to_canvas(wide)
    assert c.shape == (CANVAS, CANVAS, 3) and c.min() > 250


@pytest.mark.parametrize("angle", [-25, -24.9, -10, 0, 10, 24.9, 25])
def test_no_empty_corner_at_any_angle_in_the_range(angle):
    white = np.full((CANVAS, CANVAS, 3), 255, np.uint8)
    rng = np.random.default_rng(1)
    for _ in range(20):
        v = view(white, angle, rng, quality=None)
        assert v.min() == 255, "a corner of the view is outside the canvas"
    assert not has_border(angle)
    assert has_border(30)


def test_the_view_has_the_same_size_at_every_angle():
    c = to_canvas(building())
    assert {view(c, a).shape for a in (-25, 0, 3, 25)} == {(SIZE, SIZE, 3)}


def test_positive_angle_is_anticlockwise_on_the_display():
    c = np.full((CANVAS, CANVAS, 3), 255, np.uint8)
    cv2.line(c, (CANVAS // 2, 0), (CANVAS // 2, CANVAS), (0, 0, 0), 5)     # a vertical line
    v = view(c, 10.0, None, quality=None).mean(axis=2)
    top = np.argmin(v[20]); bottom = np.argmin(v[SIZE - 20])
    assert top < bottom - 10, "turned anticlockwise, the top of a vertical line moves to the left"
    w = view(c, -10.0, None, quality=None).mean(axis=2)
    assert np.argmin(w[20]) > np.argmin(w[SIZE - 20]) + 10


def _sharpness(img):
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def test_level_and_tilted_views_are_equally_sharp():
    """Level pictures take the same warp with a random shift, so resampling blur does not tell them from tilted ones."""
    c = to_canvas(noise(264, 3))
    level = [_sharpness(view(c, 0.0, np.random.default_rng(s), None)) for s in range(30)]
    tilted = [_sharpness(view(c, 12.0, np.random.default_rng(s), None)) for s in range(30)]
    assert abs(np.mean(level) / np.mean(tilted) - 1) < 0.12
    sharp = _sharpness(view(c, 0.0, None, None))             # no shift: a copy, much sharper than a resampled picture
    assert sharp > 1.2 * np.mean(level)


def test_the_jpeg_block_grid_is_upright_at_every_angle():
    c = to_canvas(noise(264, 5))
    def grid(v):
        g = v.astype(np.float32).mean(axis=2)
        d = np.abs(np.diff(g, axis=1)).mean(axis=0)
        return d[7::8].mean() / d.mean()
    ratios = [grid(view(c, a, np.random.default_rng(2), 60)) for a in (0, 9, 21)]
    assert min(ratios) > 1.03, "the block grid should be seen at every angle"
    plain = view(c, 0, np.random.default_rng(2), None)
    assert abs(grid(plain) - 1.0) < 0.01, "without JPEG there is no grid to find"


def test_input_is_normalised_and_channel_first():
    x = to_input(np.full((2, SIZE, SIZE, 3), 255, np.uint8))
    assert x.shape == (2, 3, SIZE, SIZE) and x.dtype == np.float32
    assert np.allclose(x[0, 0], (1 - 0.485) / 0.229, atol=1e-5)


def test_a_big_photo_is_shrunk_by_averaging():
    fine = np.zeros((528, 528, 3), np.uint8)
    fine[::2, ::2] = 255
    fine[1::2, 1::2] = 255                                    # a one-pixel checkerboard
    c = to_canvas(fine)
    assert c.std() < 10 and 110 < c.mean() < 145


def test_a_level_picture_is_resampled_like_a_turned_one_on_a_soft_photo():
    """Sharpness of one picture should not depend on the shift for level pictures more than for turned ones."""
    soft = cv2.GaussianBlur(to_canvas(noise(264, 4)), (0, 0), 1.0)
    spread = lambda a: np.std([_sharpness(view(soft, a, np.random.default_rng(s), None)) for s in range(30)]) / np.mean(
        [_sharpness(view(soft, a, np.random.default_rng(s), None)) for s in range(30)])
    assert spread(0.0) < 0.06
