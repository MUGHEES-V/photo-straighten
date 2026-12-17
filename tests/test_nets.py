"""The networks, tiny and unpretrained, so that no download is needed."""
import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import _data
import export_onnx
import train
from scene import building
from straighten import nets
from straighten.bins import BINS, decode
from straighten.onnx_model import Tilt
from straighten.view import SIZE, to_input


@pytest.fixture(scope="module", params=["vit", "cnn"])
def tiny(request):
    torch.manual_seed(0)
    return request.param, nets.build(request.param, pretrained=False, tiny=True).eval()


def test_both_networks_give_one_score_per_bin(tiny):
    kind, model = tiny
    with torch.no_grad():
        out = model(torch.zeros(2, 3, SIZE, SIZE))
    assert out.shape == (2, len(BINS))


def test_the_onnx_file_agrees_with_pytorch_and_runs_without_it(tiny, tmp_path):
    kind, model = tiny
    path = tmp_path / f"{kind}.onnx"
    export_onnx.export(model, path)
    x = np.random.default_rng(0).normal(size=(3, 3, SIZE, SIZE)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    got = Tilt(str(path)).session.run(None, {"input": x})[0]
    assert np.abs(ref - got).max() < 1e-3
    assert export_onnx.seconds(path, runs=2) > 0
    r = Tilt(str(path)).read(building(300)[:, :, ::-1].copy())
    assert -25 <= r.tilt <= 25


def test_the_training_data_gives_the_right_label(tmp_path):
    ids = np.array([f"p{i}" for i in range(60)])
    jpeg = cv2.imencode(".jpg", building(256))[1].tobytes()
    (tmp_path / "photos.bin").write_bytes(jpeg * len(ids))
    np.savez(tmp_path / "photos.npz", offsets=np.arange(len(ids) + 1) * len(jpeg), ids=ids, splits=np.array(["train"] * len(ids)))
    cache = _data.Cache(tmp_path)
    ds = train.Turned(cache, np.arange(len(ids)), size=200, seed=1)
    x, y = ds[3]
    assert x.shape == (SIZE, SIZE, 3) and x.dtype == torch.uint8 and y.shape == (len(BINS),) and abs(float(y.sum()) - 1) < 1e-5
    assert torch.equal(x, ds[3][0]), "the same item must give the same picture"
    angles = [float(decode(np.log(ds[k][1].numpy() + 1e-12), 0)) for k in range(150)]
    assert max(angles) > 15 and min(angles) < -15 and sum(abs(a) < 5 for a in angles) > 50, "half near zero, half spread out"
    seen = {k % len(ids) for k in range(len(ids))}
    assert len(seen) == len(ids)


def test_a_few_training_steps_lower_the_loss_on_a_fixed_batch():
    torch.manual_seed(0)
    model = nets.build("cnn", pretrained=False, tiny=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    from straighten.bins import soft_label
    angles = np.array([-10.0, 0.0, 12.0, 20.0])
    x = torch.from_numpy(to_input(np.stack([cv2.resize(building(200, s), (SIZE, SIZE)) for s in range(4)])))
    y = torch.from_numpy(soft_label(angles))
    losses = []
    for _ in range(25):
        loss = -(y * torch.log_softmax(model(x), dim=1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0] - 0.5


def test_the_transformer_head_uses_the_class_token_and_the_patch_mean():
    torch.manual_seed(1)
    model = nets.build("vit", tiny=True).eval()
    x = torch.randn(2, 3, SIZE, SIZE)
    with torch.no_grad():
        h = model.backbone(pixel_values=x).last_hidden_state
        want = model.head(torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1))
        assert torch.allclose(model(x), want, atol=1e-6)


def test_training_pictures_keep_up_up_and_are_sometimes_mirrored(tmp_path):
    ids = np.array([f"p{i}" for i in range(40)])
    yy, xx = np.mgrid[0:256, 0:256]
    photo = np.dstack([255 - yy, 255 - xx, np.full_like(yy, 128)]).astype(np.uint8)       # bright at the top, and at the left
    jpeg = cv2.imencode(".jpg", photo[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 98])[1].tobytes()
    (tmp_path / "photos.bin").write_bytes(jpeg * len(ids))
    np.savez(tmp_path / "photos.npz", offsets=np.arange(len(ids) + 1) * len(jpeg), ids=ids, splits=np.array(["train"] * len(ids)))
    ds = train.Turned(_data.Cache(tmp_path), np.arange(len(ids)), size=120, seed=2)
    top_bright, left_bright = [], []
    for k in range(80):
        img = ds[k][0].numpy().astype(float)                                                # height, width, colour
        top_bright.append(img[:60, :, 0].mean() > img[-60:, :, 0].mean())
        left_bright.append(img[:, :60, 1].mean() > img[:, -60:, 1].mean())
    assert all(top_bright), "a picture was turned upside down"
    assert 10 < sum(left_bright) < 70, "about half should be mirrored"


def test_normalising_on_the_gpu_matches_the_processor_path():
    v = np.random.default_rng(0).integers(0, 255, (2, SIZE, SIZE, 3), dtype=np.uint8)
    assert np.allclose(train.normalise(torch.from_numpy(v)).numpy(), to_input(v), atol=1e-5)
