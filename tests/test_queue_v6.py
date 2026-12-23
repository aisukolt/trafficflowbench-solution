import numpy as np
import pandas as pd
import pytest

from src.solution.queue_v6 import history_slice, queue_binary, window_iou, aggregate


def test_causal_history_excludes_origin_and_future():
    times = pd.date_range("2031-01-01",periods=20,freq="5min",tz="UTC").astype(str).tolist()
    values = np.arange(40).reshape(20,2)
    result = history_slice(times,values,values,np.ones_like(values,bool),12)[0]
    np.testing.assert_array_equal(result, values[:12])
    times[11] = times[12]
    with pytest.raises(ValueError): history_slice(times,values,values,values,12)


def test_onset_fallback_only_at_final_horizon():
    probability = np.zeros((6,3)); probability[-1,1] = .3
    pred = queue_binary(probability,"queue_onset",.55)
    assert pred.sum() == 1 and pred[-1,1] and not pred[:-1].any()


def test_empty_iou_and_equal_panel_weight():
    blank = np.zeros((6,3),bool)
    assert window_iou(blank,blank,~blank) == 1
    rows = [{"panel":"A","iou":1.}]*10 + [{"panel":"B","iou":0.}]
    assert aggregate(rows)[0] == .5
