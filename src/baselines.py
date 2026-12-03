import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def dense(x):
    # sparse -> плоский numpy-вектор
    return x.toarray().ravel() if hasattr(x, 'toarray') else np.asarray(x).ravel()


class Base:
    # общий интерфейс: fit(df, n_users, n_items), score(u) -> оценки по всем альбомам
    def fit(self, df, n_users, n_items):
        self.n_users, self.n_items = n_users, n_items
        self.R = csr_matrix((np.ones(len(df), dtype=np.float32),
                             (df['u'].values, df['i'].values)),
                            shape=(n_users, n_items))
        self.R.data[:] = 1.0              # бинарная матрица «взаимодействовал»
        self.df = df
        return self

    def seen(self, u):
        return self.R[u].indices

    def seen_all_items(self):
        return np.arange(self.n_items)

    def score(self, u):
        raise NotImplementedError


class Popular(Base):
    def fit(self, df, n_users, n_items):
        super().fit(df, n_users, n_items)
        self.pop = np.asarray(self.R.sum(axis=0)).ravel()
        return self

    def score(self, u):
        return self.pop


class Trending(Base):
    def __init__(self, half_life_days=30):
        self.half_life = half_life_days * 86400

    def fit(self, df, n_users, n_items):
        super().fit(df, n_users, n_items)
        t_max = df['ts'].max()
        w = 0.5 ** ((t_max - df['ts'].values) / self.half_life)
        self.trend = np.bincount(df['i'].values, weights=w, minlength=n_items)
        return self

    def score(self, u):
        return self.trend


class CoOccurrence(Base):
    def fit(self, df, n_users, n_items):
        super().fit(df, n_users, n_items)
        C = (self.R.T @ self.R).tocsr()   # items x items: сколько пользователей взаимодействовали с обоими
        pop = np.asarray(self.R.sum(axis=0)).ravel()
        C.setdiag(0)
        C.eliminate_zeros()
        C = C.tocoo()
        C.data = C.data / np.sqrt(pop[C.row] * pop[C.col] + 1e-9)   # нормировка
        self.C = C.tocsr()
        return self

    def similar_to(self, i, k=10):
        # блок «Часто берут вместе» на странице альбома i
        row = self.C[i].toarray().ravel()
        top = np.argsort(-row)[:k]
        return top[row[top] > 0]

    def score(self, u):
        return dense(self.R[u] @ self.C)


class SameBrand(Base):
    # аналог блока «Products from the same brand»: бренд = исполнитель или лейбл (поле store)
    def __init__(self, items, last_n=5):
        codes, _ = pd.factorize(items['brand'].replace('', np.nan))   # -1 для пустого бренда
        self.brand = np.asarray(codes)
        self.last_n = last_n

    def fit(self, df, n_users, n_items):
        super().fit(df, n_users, n_items)
        d = df.sort_values(['u', 'ts'])
        self.last = d.groupby('u')['i'].apply(lambda s: s.values[-self.last_n:]).to_dict()
        self.pop = np.asarray(self.R.sum(axis=0)).ravel()
        return self

    def score(self, u):
        last = self.last.get(u, [])
        brands = self.brand[last]
        brands = brands[brands >= 0]
        if len(brands) == 0:
            return self.pop
        counts = np.bincount(brands, minlength=self.brand.max() + 1)
        s = np.where(self.brand >= 0, counts[np.clip(self.brand, 0, None)], 0).astype(np.float64)
        return s + 1e-6 * self.pop            # популярность как тай-брейкер


def recently_viewed(df, u, n=10):
    # не модель, а блок интерфейса: последние n просмотренных
    d = df[df['u'] == u].sort_values('ts', ascending=False)
    return d['i'].head(n).tolist()