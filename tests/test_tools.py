"""The data and measuring code in tools/, on drawn stand-ins."""
import math

import cv2
import numpy as np
import pytest

import _data
import _metrics
import _sets
import york_roll
from scene import building


def test_the_split_is_fixed_by_the_id_and_roughly_92_2_6():
    ids = [f"places-{i}" for i in range(20000)]
    got = [_data.split_of(i) for i in ids]
    assert got == [_data.split_of(i) for i in ids]
    share = {s: got.count(s) / len(got) for s in _data.SPLITS}
    assert abs(share["train"] - 0.92) < 0.01 and abs(share["tune"] - 0.02) < 0.006 and abs(share["test"] - 0.06) < 0.01


def test_the_smaller_training_sets_lie_inside_the_larger(tmp_path):
    ids = np.array([f"p{i}" for i in range(400)])
    splits = np.array([_data.split_of(i) for i in ids])
    jpeg = cv2.imencode(".jpg", building(64))[1].tobytes()
    (tmp_path / "photos.bin").write_bytes(jpeg * len(ids))
    np.savez(tmp_path / "photos.npz", offsets=np.arange(len(ids) + 1) * len(jpeg), ids=ids, splits=splits)
    cache = _data.Cache(tmp_path)
    order = _data.train_order(cache)
    assert set(order[:50]) <= set(order[:100]) <= set(order)
    assert not np.array_equal(order, np.sort(order)), "the order must be shuffled"
    assert all(cache.splits[i] == "train" for i in order)
    assert cache.canvas(int(order[0])).shape == (264, 264, 3)
    assert set(cache.indices("tune")).isdisjoint(order) and set(cache.indices("test")).isdisjoint(order)


def test_test_angles_are_fixed_by_the_seed_and_inside_the_range():
    a, b = _data.tilt_angles(500, 3), _data.tilt_angles(500, 3)
    assert np.array_equal(a, b) and a.min() >= -25 and a.max() <= 25 and a.std() > 12


def test_error_figures():
    s = _metrics.summary([0, 1, 2, 10], [0, 0, 0, 0])
    assert s["n"] == 4 and s["mae"] == 3.25 and s["within1"] == 0.5 and s["within5"] == 0.75 and s["bias"] == 3.25 and s["worst"] == 10


@pytest.mark.parametrize("tilt", [-4.0, 0.0, 2.5, 9.0])
def test_york_tilt_from_a_vertical_direction(tilt):
    """A vertical that is tilted anticlockwise by `tilt` is drawn at the centre along (-sin, -cos): the database
    frame has x to the left, so its vector is (+sin, -cos) up to a sign."""
    t = math.radians(tilt)
    v = np.array([math.sin(t), -math.cos(t), 0.1])
    assert york_roll.tilt_from_vp_vector(v) == pytest.approx(tilt, abs=1e-6)
    assert york_roll.tilt_from_vp_vector(-v) == pytest.approx(tilt, abs=1e-6)       # the sign of the vector is arbitrary


def test_york_tilt_from_segments_agrees_with_the_direction():
    """Vertical segments drawn along a known tilt, converging a little towards a point far below the picture."""
    centre = (320.0, 240.0)
    for tilt in (-5.0, 0.0, 3.0):
        t = math.radians(tilt)
        up = np.array([-math.sin(t), -math.cos(t)])         # image direction of the tilted vertical, pointing up
        vp = np.array(centre) - 5000 * up                   # far below
        segs = []
        for x in (100, 250, 400, 550):
            p0 = np.array([x, 240.0])
            q = p0 + 150 * (p0 - vp) / np.linalg.norm(p0 - vp)
            segs.append([*p0, *q])
        got = york_roll.tilt_from_segments(np.array(segs), centre)
        assert got == pytest.approx(tilt, abs=0.8)


def test_york_segments_need_two_lines():
    assert york_roll.tilt_from_segments(np.array([[0.0, 0, 0, 10]]), (5, 5)) is None


def test_sun_gravity_tilt_has_the_sign_of_the_up_vector():
    def matrix(lean_deg, pitch_deg=30):
        """Tilt matrix with a camera pitched and its up vector leaning `lean_deg` to the right of the image."""
        p, l = math.radians(pitch_deg), math.radians(lean_deg)
        up = np.array([math.sin(l) * math.cos(p), -math.sin(p), math.cos(l) * math.cos(p)])
        m = np.zeros((3, 4)); m[2, :3] = up
        return m
    assert _sets.gravity_tilt(matrix(0)) == pytest.approx(0.0, abs=1e-9)
    # up leaning right in the picture means the verticals lean right at the top: a clockwise tilt, negative here
    assert _sets.gravity_tilt(matrix(4)) == pytest.approx(-4.0, abs=1e-6)
    assert _sets.gravity_tilt(matrix(-4)) == pytest.approx(4.0, abs=1e-6)
