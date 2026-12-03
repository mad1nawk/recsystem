import numpy as np
import pandas as pd
from src.metrics import evaluate
from src.split import leave_one_out


class Dummy:
    def __init__(self, scores):
        self._s = scores

    def score(self, u):
        return self._s

    def seen(self, u):
        return np.array([], dtype=int)

    def seen_all_items(self):
        return np.arange(len(self._s))


def test_ndcg_second_place():
    s = np.zeros(20)
    s[7], s[5] = 2.0, 1.0
    r = evaluate(Dummy(s), pd.DataFrame({'u': [0], 'i': [5]}), K=3)
    assert r['HR@3'] == 1.0
    assert abs(r['NDCG@3'] - 1 / np.log2(3)) < 1e-9
    assert abs(r['MRR@3'] - 0.5) < 1e-9


def test_miss_gives_zero():
    s = np.arange(20, dtype=float)             # самый высокий балл у фильма 19
    r = evaluate(Dummy(s), pd.DataFrame({'u': [0], 'i': [0]}), K=3)
    assert r['HR@3'] == 0.0 and r['NDCG@3'] == 0.0


def test_split_has_no_time_leakage():
    ratings = pd.DataFrame({'u': [0] * 5, 'i': [1, 2, 3, 4, 5],
                            'rating': [5] * 5, 'ts': [10, 20, 30, 40, 50]})
    train, val, test = leave_one_out(ratings)
    assert test['i'].tolist() == [5] and val['i'].tolist() == [4]
    assert train['ts'].max() < val['ts'].iloc[0] < test['ts'].iloc[0]
    assert sorted(train['i'].tolist()) == [1, 2, 3]