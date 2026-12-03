import json
import numpy as np
import pandas as pd
from src.data import load_dataset, index_ids
from src.split import leave_one_out
from src.metrics import evaluate
from src.baselines import Popular, Trending, CoOccurrence, SameBrand
from src.classic import ContentBased, ItemKNN, UserKNN, Hybrid

K = 10
ratings, items = load_dataset()
ratings, items, u2i, i2i = index_ids(ratings, items)
train, val, test = leave_one_out(ratings)
nU, nI = ratings['u'].nunique(), len(items)

def build(df):
    return {
        'Popular': Popular().fit(df, nU, nI),
        'Trending': Trending().fit(df, nU, nI),
        'CoOccurrence': CoOccurrence().fit(df, nU, nI),
        'SameBrand': SameBrand(items).fit(df, nU, nI),
        'Content': ContentBased(items).fit(df, nU, nI),
        'ItemKNN': ItemKNN(50).fit(df, nU, nI),
        'UserKNN': UserKNN(50).fit(df, nU, nI)
    }

# 1. Подбор веса гибрида на validation
models = build(train)
pop_train = np.bincount(train['i'], minlength=nI) / len(train)
val_sample = val.sample(min(1000, len(val)), random_state=0)

best_a, best = None, -1.0
for a in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
    h = Hybrid([models['ItemKNN'], models['Content']], [a, 1 - a],
               fallback=models['Popular']).fit(train, nU, nI)
    r = evaluate(h, val_sample, K, pop_train)
    print('alpha', a, {k: round(v, 4) for k, v in r.items()})
    if r[f'NDCG@{K}'] > best:
        best_a, best = a, r[f'NDCG@{K}']
print('best alpha =', best_a)

# 2. Финал: переобучаем на train+val
trainval = pd.concat([train, val], ignore_index=True)
pop_tv = np.bincount(trainval['i'], minlength=nI) / len(trainval)
final = build(trainval)
final['Hybrid'] = Hybrid([final['ItemKNN'], final['Content']], [best_a, 1 - best_a],
                         fallback=final['Popular']).fit(trainval, nU, nI)

# 3. Mini-HSTU с улучшенными параметрами
from src.modern import MiniHSTURecommender

# Улучшенные параметры
hstu = MiniHSTURecommender(
    d=128,           # минимум для 1985 items
    heads=4,         # 128//4 = 32 dim на голову
    layers=3,        # больше глубины
    max_len=50,
    epochs=100,      # 150 может быть много с early stopping
    bs=64,
    lr=3e-4,         # стандарт для transformer
    warmup_epochs=5, # 10% от epochs
    grad_clip=1.0,
    dropout=0.1,     # не больше 0.2
    patience=20      # 20 достаточно
).fit(train, nU, nI)

print('HSTU val:', evaluate(hstu, val, K, pop_train))
hstu.set_history(trainval, nU, nI)
final['Mini-HSTU'] = hstu

results = {name: evaluate(m, test, K, pop_tv) for name, m in final.items()}
table = pd.DataFrame(results).T.round(4)
print(table)
table.to_csv('results.csv')
json.dump(results, open('results.json', 'w'), indent=2)

# 4. Качество по длине истории
hist_len = trainval.groupby('u').size()
bins = pd.cut(hist_len, [0, 5, 10, 20, 10 ** 6], labels=['<=5', '6-10', '11-20', '>20'])
rows = []
for name, m in final.items():
    for g in bins.cat.categories:
        users = bins[bins == g].index
        part = test[test['u'].isin(users)]
        if len(part):
            rows.append((name, g, evaluate(m, part, K)[f'NDCG@{K}']))
print(pd.DataFrame(rows, columns=['model', 'history', f'NDCG@{K}']).pivot(
    index='model', columns='history', values=f'NDCG@{K}').round(4))