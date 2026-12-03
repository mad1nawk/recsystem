import numpy as np


def evaluate(model, target, K=10, item_pop=None):
    # model.score(u) -> вектор оценок по всем фильмам; model.seen(u) -> уже виденные
    hits, ndcgs, mrrs, novelty = [], [], [], []
    recommended = set()
    for u, i_true in zip(target['u'].values, target['i'].values):
        s = np.asarray(model.score(u), dtype=np.float64).copy()
        s[model.seen(u)] = -np.inf                  # не рекомендуем уже виденное
        top = np.argpartition(-s, K)[:K]
        top = top[np.argsort(-s[top])]              # топ-K по убыванию
        recommended.update(top.tolist())
        if item_pop is not None:
            novelty.append(np.mean(-np.log2(item_pop[top] + 1e-12)))
        pos = np.where(top == i_true)[0]
        if len(pos):
            rank = pos[0]                           # 0 = первое место
            hits.append(1.0)
            ndcgs.append(1.0 / np.log2(rank + 2))
            mrrs.append(1.0 / (rank + 1))
        else:
            hits.append(0.0); ndcgs.append(0.0); mrrs.append(0.0)
    out = {f'HR@{K}': float(np.mean(hits)),
           f'NDCG@{K}': float(np.mean(ndcgs)),
           f'MRR@{K}': float(np.mean(mrrs)),
           f'Coverage@{K}': len(recommended) / len(model.seen_all_items())}
    if novelty:
        out[f'Novelty@{K}'] = float(np.mean(novelty))
    return out