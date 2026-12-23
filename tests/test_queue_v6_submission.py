import pandas as pd
import pytest
from src.solution.build_queue_v6_submission import replace_ongoing


def test_replacement_preserves_other_windows_and_order():
    old=pd.DataFrame({"window_id":["onset","ongoing"],"timestamp":["t","t"],"link_id":["a","a"],"queue_pred":[1,0]})
    new=old.iloc[1:].copy(); new.queue_pred=1
    result,changed=replace_ongoing(old,new)
    assert changed==1 and result.queue_pred.tolist()==[1,1]
    pd.testing.assert_frame_equal(result.iloc[:1],old.iloc[:1])
    new.link_id="unknown"
    with pytest.raises(ValueError): replace_ongoing(old,new)
