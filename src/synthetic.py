import numpy as np
import pandas as pd

BRANDS = ['Alpha Records', 'Beta Music', 'Gamma Sound', 'Delta Label', 'Epsilon Band']
GENRES = ['Rock', 'Pop', 'Jazz', 'Classical', 'Electronic']


def make_demo_data(n_users=120, n_items=80, seed=0):
    # маленький игрушечный датасет в том же формате, что и данные после prepare_amazon
    rng = np.random.default_rng(seed)
    genre = rng.choice(GENRES, n_items)
    items = pd.DataFrame({'item_id': np.arange(1, n_items + 1),
                          'asin': [f'B{k:09d}' for k in range(n_items)],
                          'title': [f'Album {k} {genre[k]}' for k in range(n_items)],
                          'brand': rng.choice(BRANDS, n_items),
                          'genres': genre,
                          'description': ['demo album'] * n_items})
    rows = []
    for u in range(1, n_users + 1):
        fav = rng.choice(GENRES)
        liked = items[items['genres'] == fav]['item_id'].values
        pool = np.concatenate([liked, liked, items['item_id'].values])
        chosen = list(dict.fromkeys(rng.choice(pool, size=int(rng.integers(8, 30)))))
        for k, i in enumerate(chosen):
            rows.append((u, int(i), float(rng.integers(1, 6)), 1_000_000 + u * 10 + k * 1000))
    return pd.DataFrame(rows, columns=['user_id', 'item_id', 'rating', 'ts']), items