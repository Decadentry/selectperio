import numpy as np
import pandas as pd

from selectperio.nhanes import max_probing_depth, recode_ohq


def test_recode_ohq_codes():
    ohq = pd.DataFrame({
        "SEQN": [1.0, 2.0], "OHQ835": [1.0, 9.0], "OHQ845": [5.0, 7.0], "OHQ850": [2.0, 1.0],
        "OHQ855": [2.0, 2.0], "OHQ860": [1.0, 2.0], "OHQ865": [2.0, 2.0], "OHQ870": [5.4e-79, 77.0],
        "OHQ875": [7.0, 3.0],
    })
    r = recode_ohq(ohq)
    assert r.loc[0, ["q1", "q2", "q3", "q5", "q7", "q8"]].tolist() == [1, 5, 0, 1, 0, 7]
    assert np.isnan(r.loc[1, "q1"]) and np.isnan(r.loc[1, "q2"]) and np.isnan(r.loc[1, "q7"])
    assert r.loc[1, "q3"] == 1


def test_max_probing_depth_ignores_99():
    per = pd.DataFrame({"OHX02PCD": [3.0, 99.0], "OHX02PCM": [6.0, np.nan], "OHX03PCA": [2.0, 4.0],
                        "OHX02LAD": [9.0, 9.0]})
    assert max_probing_depth(per).tolist() == [6.0, 4.0]
