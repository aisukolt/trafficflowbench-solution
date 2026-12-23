import unittest

import numpy as np
import pandas as pd
from pathlib import Path
from tempfile import TemporaryDirectory

from src.solution.task1_interpolation import interpolate_axis, interpolate_residuals, fit_profile, predict_frame


class InterpolationTest(unittest.TestCase):
    def test_linear_fill_and_distance(self) -> None:
        values = np.array([[0.0, np.nan, 2.0, np.nan]])
        filled, distance = interpolate_axis(values, axis=1)
        np.testing.assert_allclose(filled, [[0.0, 1.0, 2.0, 2.0]])
        np.testing.assert_allclose(distance, [[0.0, 1.0, 0.0, 1.0]])

    def test_blend_stays_finite_without_observations(self) -> None:
        residuals = np.array([[np.nan, 2.0], [np.nan, np.nan]])
        result = interpolate_residuals(residuals)
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(result.shape, residuals.shape)

    def test_empty_observations_retain_profile(self):
        np.testing.assert_array_equal(interpolate_residuals(np.full((3, 4), np.nan)), np.zeros((3, 4)))

    def test_profile_excludes_holdout_and_uses_topology_order(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'network').mkdir()
            (root / 'train/mainline_states').mkdir(parents=True)
            pd.DataFrame({'mainline_link_id': ['Z', 'A'], 'order_index': [0, 1]}).to_csv(
                root / 'network/lwr_mainline_topology.csv', index=False)
            pd.DataFrame({'link_id': ['A', 'Z'], 'lanes': [2, 4]}).to_csv(root / 'network/links.csv', index=False)
            for day, speed in [('2030-12-31', 50.), ('2031-01-01', 999.)]:
                pd.DataFrame({'timestamp': [day+'T00:00:00Z']*2, 'link_id': ['A', 'Z'],
                              'pct_observed': [100]*2, 'speed_kmh': [speed]*2,
                              'flow_vph': [200., 400.]}).to_parquet(
                    root / 'train/mainline_states' / ('synthetic_mainline_'+day.replace('-', '_')+'.parquet'))
            profile = fit_profile(root, '2031-01-01')
            self.assertEqual(list(profile['index']), ['Z', 'A'])
            self.assertEqual(profile['fit_days'], 1)
            np.testing.assert_allclose(profile['mean'][:, :, 0], 50.)
            frame = pd.DataFrame({'timestamp': ['2031-01-01T00:00:00Z']*2, 'link_id': ['A', 'Z'],
                                  'pct_observed': [100]*2, 'speed_kmh': [np.nan]*2, 'flow_vph': [np.nan]*2})
            original = frame.copy(deep=True)
            pred = predict_frame(frame, profile)['spatiotemporal']
            np.testing.assert_allclose(pred, [[50, 200], [50, 400]])
            pd.testing.assert_frame_equal(frame, original)


if __name__ == "__main__":
    unittest.main()
