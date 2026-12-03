from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent      # корень проекта (папка выше src/)


def load_dataset(path=None):
    # читает файлы, которые создал src/prepare_amazon.py
    path = Path(path) if path else ROOT / 'data' / 'amazon_cds'
    ratings = pd.read_csv(path / 'interactions.csv')                       # user_id, item_id, rating, ts
    items = pd.read_csv(path / 'items.csv', keep_default_na=False)         # item_id, asin, title, brand, genres, description
    return ratings, items


def index_ids(ratings, items):
    # приводим id к 0..N-1: так удобно строить матрицы и эмбеддинги
    users = sorted(ratings['user_id'].unique())
    item_ids = sorted(ratings['item_id'].unique())
    user2idx = {u: k for k, u in enumerate(users)}
    item2idx = {i: k for k, i in enumerate(item_ids)}
    ratings = ratings.copy()
    ratings['u'] = ratings['user_id'].map(user2idx)
    ratings['i'] = ratings['item_id'].map(item2idx)
    items = items[items['item_id'].isin(item2idx)].copy()
    items['i'] = items['item_id'].map(item2idx)
    items = items.sort_values('i').reset_index(drop=True)
    assert len(items) == len(item2idx), 'у части айтемов нет описания: перезапусти prepare_amazon'
    return ratings, items, user2idx, item2idx