import cv2
import numpy as np
import pytest

from scene import building, constant_model
from straighten.cli import main
from straighten.view import to_canvas, view

pytest.importorskip("onnx")


@pytest.fixture()
def photo(tmp_path):
    p = tmp_path / "in.jpg"
    cv2.imwrite(str(p), building(500))
    return p


def test_a_tilt_is_read_and_removed(tmp_path, photo):
    model = tmp_path / "m.onnx"
    constant_model(model, 6.0)
    out = tmp_path / "out.jpg"
    assert main([str(photo), "--model", str(model), "--out", str(out)]) == 0
    got = cv2.imread(str(out))
    assert got.shape[0] < 500 and got.shape[1] < 500


def test_a_small_tilt_leaves_the_photo_alone(tmp_path, photo):
    model = tmp_path / "m.onnx"
    constant_model(model, 0.1)
    out = tmp_path / "out.jpg"
    assert main([str(photo), "--model", str(model), "--out", str(out)]) == 0
    assert cv2.imread(str(out)).shape == (500, 500, 3)


def test_a_tilt_at_the_edge_of_the_range_is_refused_unless_forced(tmp_path, photo):
    model = tmp_path / "m.onnx"
    constant_model(model, 25.0)
    out = tmp_path / "out.jpg"
    assert main([str(photo), "--model", str(model), "--out", str(out)]) == 2
    assert not out.exists()
    assert main([str(photo), "--model", str(model), "--out", str(out), "--force"]) == 0
    assert out.exists()


def test_a_missing_file_is_an_error(tmp_path):
    assert main([str(tmp_path / "none.jpg"), "--model", "x", "--out", str(tmp_path / "o.jpg")]) == 1


def test_the_angle_can_be_given_by_hand(tmp_path, photo):
    out = tmp_path / "o.jpg"
    assert main([str(photo), "--model", "unused", "--out", str(out), "--angle", "-10"]) == 0
    assert cv2.imread(str(out)).shape[0] < 500
    assert main([str(photo), "--model", "unused", "--out", str(out), "--angle", "30"]) == 2


def test_the_model_object_reads_its_answer(tmp_path):
    from straighten.onnx_model import Tilt
    model = tmp_path / "m.onnx"
    constant_model(model, -8.0)
    r = Tilt(str(model)).read(building(300)[:, :, ::-1].copy())
    assert abs(r.tilt + 8.0) < 0.3 and r.confidence > 0.5 and not r.at_limit
