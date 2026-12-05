import numpy as np

from robot_data_curation.filters import (
    discontinuity_score,
    grasp_completeness_score,
    max_run,
    zigzag,
)


def _ep(grip):
    a = np.zeros((len(grip), 20), np.float32); a[:, 19] = grip; return a


def test_zigzag_full_cycle():
    g = np.concatenate([np.full(5, .07), np.linspace(.07, .34, 10), np.linspace(.34, .2, 5), np.full(10, .2),
                        np.linspace(.2, .34, 5), np.linspace(.34, .07, 5), np.full(4, .07)])
    assert "".join("u" if m > 0 else "d" for m in zigzag(g, 0.07)) == "udud"
    assert grasp_completeness_score(_ep(np.append(g, g[-1]))) == 0.0


def test_truncated_is_incomplete():
    g = np.concatenate([np.full(5, .07), np.linspace(.07, .34, 10), np.linspace(.34, .2, 5), np.full(10, .2)])
    assert grasp_completeness_score(_ep(np.append(g, g[-1]))) == 1.0


def test_max_run_and_discontinuity():
    assert max_run(np.array([0, 1, 1, 0, 1, 1, 1], bool)) == 3
    a = np.zeros((10, 3)); a[5, 1] = 2.0
    assert discontinuity_score(a) == 2.0
