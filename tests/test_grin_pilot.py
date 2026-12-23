import numpy as np
import pytest
import torch

from src.solution.grin_pilot import infer, observed_input, score, select_blend, sensor_graph, split_rows


def test_hidden_truth_cannot_change_input():
    values = np.arange(12, dtype=float).reshape(3, 2, 2)
    observed = np.ones_like(values, bool)
    observed[1] = False
    first, mask = observed_input(values, observed, np.array([1, 2]), np.array([2, 3]))
    values[1] = 999999
    second, _ = observed_input(values, observed, np.array([1, 2]), np.array([2, 3]))
    np.testing.assert_array_equal(first, second)
    assert not mask[1].any()
    assert not first[1].any()


def test_time_split_disjoint_and_rejects_other_months():
    selection, test = split_rows(["2031-02-01", "2031-02-14", "2031-02-15", "2031-02-28"])
    np.testing.assert_array_equal(selection, [True, True, False, False])
    assert (selection ^ test).all()
    with pytest.raises(ValueError):
        split_rows(["2031-03-01"])


def test_macro_regime_score_and_baseline_preserving_blend():
    truth = np.zeros((6, 2))
    regimes = np.array(["R1", "R1", "R1", "R2", "R3", "R3"])
    value, _ = score(truth, truth, regimes)
    assert value == 1
    chosen, _ = select_blend(truth, truth, truth+1, regimes)
    assert chosen["grin_weight"] == 0
    with pytest.raises(ValueError):
        score(truth, truth, np.repeat("R1", 6))


def test_inference_cannot_borrow_other_split_context():
    class Identity(torch.nn.Module):
        def forward(self, x, mask, u):
            assert float(x.max()) <= 7
            return x

    values = np.broadcast_to(np.arange(2, 12)[:, None, None], (10, 3, 2)).astype(np.float32).copy()
    values[6:] = 999
    data = {"x": values, "observed": np.ones_like(values, bool),
            "u": np.zeros((10, 3, 5), np.float32)}
    result = infer(Identity(), data, np.zeros(2), np.ones(2), torch.device("cpu"), 2, 0, 6)
    np.testing.assert_array_equal(result, values[:6])


def test_graph_preserves_topology_and_connects_sensor_gaps_by_location():
    direct = np.zeros((4, 4), np.float32)
    direct[0, 2] = 1
    graph = sensor_graph(direct, [30., 10., 40., 20.])
    assert graph[0, 2] == 1
    assert graph[3, 1] == graph[0, 3] == graph[2, 0] == 1
    assert not np.diag(graph).any()
    assert ((graph+graph.T).sum(axis=0) > 0).all()
    assert direct.sum() == 1  # The source topology was not mutated.
