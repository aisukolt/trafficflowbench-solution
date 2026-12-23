import numpy as np
import pandas as pd
from scipy import sparse

from src.solution.odme_holdout import grouped_folds, relative_error
from src.solution.grin_physics import fd_terms, summarize


def test_duplicate_equations_stay_in_same_fold():
    a=sparse.vstack([sparse.eye(8),sparse.eye(8)]).tocsr()
    folds=grouped_folds(a)
    np.testing.assert_array_equal(folds[:8],folds[8:])
    assert set(folds)==set(range(5))
    assert relative_error(np.ones(3),np.ones(3))==0


def test_fd_per_lane_invariant_to_lane_replication():
    params=pd.DataFrame({"lanes":[1.,3.],"free_speed_kmh":[100.,100.],
                         "capacity_vph":[2000.,6000.],"critical_density":[20.,60.],"k_jam":[100.,300.]})
    prediction=np.array([[80.,1000.],[80.,3000.]])
    a=fd_terms(prediction[:1],params.iloc[:1])
    b=fd_terms(prediction[1:],params.iloc[1:])
    np.testing.assert_allclose(a,b)
    assert a==(250.,1000.)


def test_missing_conservation_is_not_perfect_score():
    row=dict(panel="A",split="test",method="baseline",regime="R1",targets=10,
             low_flow=0,fd_numerator=0,fd_denominator=100,speed_sq=0,flow_sq=0,
             density_error=0,density_truth=10,conservation_error=0,transitions=0)
    result=summarize([row]).iloc[0]
    assert pd.isna(result.conservation_proxy)
    assert result.S_state==1 and result.S_FD==1
