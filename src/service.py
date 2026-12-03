import os
import numpy as np
from .data import load_dataset, index_ids
from .baselines import Popular, CoOccurrence
from .classic import ContentBased, ItemKNN, Hybrid


class RecService:
    def __init__(self):
        if os.getenv('RECSYS_DEMO') == '1':           # демо-режим: для тестов и CI
            from .synthetic import make_demo_data
            ratings, items = make_demo_data()
        else:
            ratings, items = load_dataset(os.getenv('DATA_PATH'))   # None -> data/amazon_cds
        self.ratings, self.items, self.u2i, self.i2i = index_ids(ratings, items)
        self.idx2item = {v: k for k, v in self.i2i.items()}
        self.titles = dict(zip(self.items['i'], self.items['title']))
        nU, nI = len(self.u2i), len(self.i2i)
        df = self.ratings[['u', 'i', 'ts']]
        self.pop = Popular().fit(df, nU, nI)
        self.cooc = CoOccurrence().fit(df, nU, nI)
        self.content = ContentBased(self.items).fit(df, nU, nI)
        self.knn = ItemKNN(50).fit(df, nU, nI)
        self.hybrid = Hybrid([self.knn, self.content], [0.4, 0.6],
                             fallback=self.pop).fit(df, nU, nI)
        self.models = {'popular': self.pop, 'item_knn': self.knn,
                       'content': self.content, 'hybrid': self.hybrid}
        self.version = '1.0.0'

    def _pack(self, idx, scores):
        return [{'item_id': int(self.idx2item[i]), 'title': str(self.titles.get(i, '')),
                 'score': float(scores[i])} for i in idx if np.isfinite(scores[i])]

    def _top(self, scores, seen, k):
        s = np.asarray(scores, dtype=np.float64).copy()
        s[seen] = -np.inf                              # не рекомендуем уже виденное
        k = min(k, len(s) - 1)
        top = np.argpartition(-s, k)[:k]
        top = top[np.argsort(-s[top])]
        return self._pack(top, s)

    def recommend(self, user_id, k=10, model='hybrid'):
        if user_id not in self.u2i:
            return None                                # неизвестный пользователь: решает вызывающий код
        u = self.u2i[user_id]
        m = self.models[model]
        return self._top(m.score(u), m.seen(u), k)

    def popular(self, k=10):
        return self._top(self.pop.pop, np.array([], dtype=int), k)

    def similar(self, item_id, k=10):
        if item_id not in self.i2i:
            return None
        idx = self.i2i[item_id]
        top = self.cooc.similar_to(idx, k)
        row = self.cooc.C[idx].toarray().ravel()
        return self._pack(top, row)