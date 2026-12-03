import argparse
import gzip
import json
from array import array
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def read_reviews(path):
    # потоково читаем .jsonl или .jsonl.gz и храним только user, item, rating, время (текст отзывов не нужен)
    users, items = {}, {}
    u_arr, i_arr, t_arr, r_arr = array('q'), array('q'), array('q'), array('f')

    # Выбираем функцию открытия в зависимости от расширения файла
    opener = gzip.open if str(path).endswith('.gz') else open

    with opener(path, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            u, i = r.get('user_id'), r.get('parent_asin')
            t = r.get('timestamp', r.get('sort_timestamp'))
            if not u or not i or t is None:
                continue
            u_arr.append(users.setdefault(u, len(users)))
            i_arr.append(items.setdefault(i, len(items)))
            t_arr.append(int(t))
            r_arr.append(float(r.get('rating') or 0.0))

    df = pd.DataFrame({'u': np.frombuffer(u_arr, dtype=np.int64),
                       'i': np.frombuffer(i_arr, dtype=np.int64),
                       'ts': np.frombuffer(t_arr, dtype=np.int64),
                       'rating': np.frombuffer(r_arr, dtype=np.float32)})
    if df['ts'].median() > 1e11:  # время может быть в миллисекундах
        df['ts'] = df['ts'] // 1000
    asin_by_idx = list(items.keys())  # индекс -> parent_asin
    return df, asin_by_idx


def k_core(df, k=5):
    # повторяем, пока у каждого пользователя и у каждого айтема не станет >= k взаимодействий
    while True:
        keep = (df.groupby('u')['i'].transform('size') >= k) & (df.groupby('i')['u'].transform('size') >= k)
        if keep.all():
            return df
        df = df[keep]


def read_meta(path, wanted):
    meta = {}
    # Выбираем функцию открытия в зависимости от расширения файла
    opener = gzip.open if str(path).endswith('.gz') else open

    with opener(path, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            a = r.get('parent_asin')
            if a in wanted and r.get('title'):
                cats = [str(c) for c in (r.get('categories') or [])]
                desc = ' '.join(str(x) for x in (r.get('description') or []))[:300]
                meta[a] = {'title': r['title'], 'brand': r.get('store') or '',
                           'genres': '|'.join(cats), 'description': desc}
    return meta


def main(reviews, meta_path, out_dir, k=5, max_users=10000, seed=0):
    df, asin_by_idx = read_reviews(reviews)
    print('сырых взаимодействий:', len(df))
    df = df.sort_values('ts').drop_duplicates(['u', 'i'], keep='first')  # один пользователь - один раз на айтем
    df = k_core(df, k)
    users = df['u'].unique()
    if len(users) > max_users:
        keep_u = np.random.default_rng(seed).choice(users, max_users, replace=False)
        df = k_core(df[df['u'].isin(keep_u)], k)
    wanted = {asin_by_idx[i] for i in df['i'].unique()}
    meta = read_meta(meta_path, wanted)
    df = k_core(df[df['i'].map(lambda i: asin_by_idx[i] in meta)], k)  # только айтемы с описанием
    # новые сквозные id: 1..N (так удобно для API)
    df['user_id'] = pd.factorize(df['u'], sort=True)[0] + 1
    item_codes, item_uniques = pd.factorize(df['i'], sort=True)
    df['item_id'] = item_codes + 1
    items = pd.DataFrame({'item_id': np.arange(1, len(item_uniques) + 1),
                          'asin': [asin_by_idx[i] for i in item_uniques]})
    items = pd.concat([items, pd.DataFrame([meta[a] for a in items['asin']])], axis=1)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df[['user_id', 'item_id', 'rating', 'ts']].to_csv(out / 'interactions.csv', index=False)
    items.to_csv(out / 'items.csv', index=False)
    n_u, n_i, n = df['user_id'].nunique(), len(items), len(df)
    print(f'пользователей={n_u}, айтемов={n_i}, взаимодействий={n}, разреженность={1 - n / (n_u * n_i):.4%}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--reviews', required=True)
    p.add_argument('--meta', required=True)
    p.add_argument('--out', default=str(ROOT / 'data' / 'amazon_cds'))
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--max-users', type=int, default=10000)
    a = p.parse_args()
    main(a.reviews, a.meta, a.out, a.k, a.max_users)