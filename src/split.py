import pandas as pd


def leave_one_out(ratings):
    r = ratings.sort_values(['u', 'ts', 'i']).copy()
    r['rank'] = r.groupby('u').cumcount(ascending=False)   # 0 = самое свежее
    n = r.groupby('u')['i'].transform('size')
    r = r[n >= 3]                                          # нужен train + val + test
    test = r[r['rank'] == 0][['u', 'i', 'ts']]
    val = r[r['rank'] == 1][['u', 'i', 'ts']]
    train = r[r['rank'] >= 2][['u', 'i', 'rating', 'ts']]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)