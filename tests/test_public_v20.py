import numpy as np
import pytest

from src.solution.run_public_v20 import onset_mask


def test_onset_mask_keeps_thresholded_links():
    assert onset_mask(np.array([0.2, 0.7, 0.8])).tolist() == [False, True, True]


def test_onset_mask_falls_back_to_single_best_link():
    assert onset_mask(np.array([0.2, 0.4, 0.3])).tolist() == [False, True, False]


def test_onset_mask_rejects_invalid_probabilities():
    with pytest.raises(ValueError):
        onset_mask(np.array([0.2, np.nan]))
