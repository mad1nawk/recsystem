import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from .baselines import Base, dense


def _keep_top_k_per_row(S, k):
    # оставляем в каждой строке только k самых больших значений
    S = S.tocsr()
    rows, cols, vals = [], [], []
    for r in range(S.shape[0]):
        start, end = S.indptr[r], S.indptr[r + 1]
        idx, v = S.indices[start:end], S.data[start:end]
        if len(v) > k:
            top = np.argpartition(-v, k)[:k]
            idx, v = idx[top], v[top]
        rows.extend([r] * len(idx))
        cols.extend(idx)
        vals.extend(v)
    return csr_matrix((vals, (rows, cols)), shape=S.shape)


class ContentBased(Base):
    def __init__(self, items):
        # текст альбома: название + бренд + категории + начало описания
        text = (items['title'] + ' ' + items['brand'] + ' ' +
                items['genres'].str.replace('|', ' ', regex=False) + ' ' + items['description'])
        self.X = normalize(TfidfVectorizer(stop_words='english', max_features=50000).fit_transform(text))

    def score(self, u):
        hist = self.R[u].indices
        if len(hist) == 0:
            return np.zeros(self.n_items)
        profile = np.asarray(self.X[hist].mean(axis=0)).ravel()
        return np.asarray(self.X @ profile).ravel()


class ItemKNN(Base):
    def __init__(self, k=50):
        self.k = k

    def fit(self, df, n_users, n_items):
        super().fit(df, n_users, n_items)
        Rn = normalize(self.R, axis=0)           # столбцы -> единичной длины
        S = (Rn.T @ Rn).tocsr()                  # косинусная близость items x items
        S.setdiag(0)
        S.eliminate_zeros()
        self.S = _keep_top_k_per_row(S, self.k)
        return self

    def score(self, u):
        return dense(self.R[u] @ self.S.T)


class UserKNN(Base):
    def __init__(self, k=50):
        self.k = k

    def fit(self, df, n_users, n_items):
        super().fit(df, n_users, n_items)
        Rn = normalize(self.R, axis=1)           # строки -> единичной длины
        S = (Rn @ Rn.T).tocsr()                  # косинусная близость users x users
        S.setdiag(0)
        S.eliminate_zeros()
        self.S = _keep_top_k_per_row(S, self.k)
        return self

    def score(self, u):
        return dense(self.S[u] @ self.R)


def _minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo + 1e-12)


class Hybrid(Base):
    def __init__(self, models, weights, fallback=None, min_hist=3):
        self.models, self.weights = models, weights
        self.fallback, self.min_hist = fallback, min_hist

    def fit(self, df, n_users, n_items):
        super().fit(df, n_users, n_items)        # дочерние модели уже обучены отдельно
        return self

    def score(self, u):
        if self.fallback is not None and len(self.R[u].indices) < self.min_hist:
            return self.fallback.score(u)        # холодный старт -> Popular
        return sum(w * _minmax(m.score(u)) for m, w in zip(self.models, self.weights))