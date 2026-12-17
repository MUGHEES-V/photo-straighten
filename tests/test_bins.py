import numpy as np
import pytest

from straighten.bins import BINS, confidence, decode, soft_label


def test_bins_cover_the_range_in_half_degrees():
    assert BINS[0] == -25 and BINS[-1] == 25 and len(BINS) == 101
    assert np.allclose(np.diff(BINS), 0.5)


@pytest.mark.parametrize("angle", [-25, -13.3, -0.2, 0, 0.7, 8.25, 24.9])
def test_soft_label_adds_to_one_and_decodes_back(angle):
    p = soft_label(angle)[0]
    assert abs(p.sum() - 1) < 1e-5
    assert abs(BINS[p.argmax()] - angle) <= 0.25 + 1e-6
    assert abs(decode(np.log(p + 1e-12), 4) - angle) < 0.1 if abs(angle) < 24 else True


def test_a_near_miss_costs_less_than_a_far_one():
    target = soft_label(5.0)[0]
    near, far = soft_label(5.5)[0], soft_label(12.0)[0]
    ce = lambda q: -(target * np.log(q + 1e-9)).sum()
    assert ce(near) < ce(far) - 1.0


def test_window_decoding_ignores_a_far_second_peak():
    logits = np.full(len(BINS), -20.0)
    logits[np.abs(BINS - 10) < 0.3] = 5.0           # the main peak at +10
    logits[np.abs(BINS + 20) < 0.3] = 3.0           # a weaker one at -20
    assert abs(decode(logits, 4) - 10) < 0.3
    assert 0 < decode(logits, None) < 8              # the mean over all bins is pulled towards the other peak


def test_window_zero_is_the_peak_bin_and_batches_work():
    logits = np.stack([soft_label(a)[0] for a in (-3.0, 4.0)])
    out = decode(np.log(logits + 1e-12), 0)
    assert np.allclose(out, [-3.0, 4.0], atol=0.26)


def test_confidence_is_high_for_a_sharp_answer_and_low_for_a_flat_one():
    assert confidence(np.log(soft_label(3.0)[0] + 1e-9)) > 0.9
    assert confidence(np.zeros(len(BINS))) < 0.2
