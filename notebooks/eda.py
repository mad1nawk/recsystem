import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.data import load_dataset

# 1. Загружаем подготовленный датасет
ratings, items = load_dataset()

# 2. Базовая статистика
n_users = ratings['user_id'].nunique()
n_items = items['item_id'].nunique()
n_inter = len(ratings)
sparsity = (1 - n_inter / (n_users * n_items)) * 100

print(f"Unique users: {n_users}")
print(f"Unique albums: {n_items}")
print(f"Total interactions: {n_inter}")
print(f"Sparsity of the matrix(разреженность): {sparsity:.4f}%")

# 3. Активность пользователей (длина истории)
user_counts = ratings.groupby('user_id').size()
print("\n--- Length of user history ---")
print(user_counts.describe(percentiles=[0.5, 0.75, 0.9]))
print(f"Percentage of users with <= 5 ratings: {(user_counts <= 5).mean() * 100:.1f}%")

# 4. Популярность альбомов (длинный хвост)
item_counts = ratings.groupby('item_id').size()
print("\n--- Popularity of albums ---")
print(item_counts.describe(percentiles=[0.5, 0.9]))
top_10_share = item_counts.nlargest(int(n_items * 0.1)).sum() / n_inter * 100
print(f"The top 10% of the most popular albums are collected by {top_10_share:.1f}% of all ratings")

# 5. Распределение оценок и топ жанров/брендов
print("\n--- Distribution of ratings (1-5) ---")
print(ratings['rating'].value_counts(normalize=True).sort_index() * 100)

if 'genres' in items.columns:
    print("\n--- Top 5 genres ---")
    print(items['genres'].value_counts().head(5))

# 6. 2 графика
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# График 1: Распределение длины истории пользователей
user_counts[user_counts <= 30].hist(bins=25, ax=axes[0], color='steelblue', edgecolor='black')
axes[0].set_title('Distribution of user history length (<= 30)')
axes[0].set_xlabel('Number of albums rated')
axes[0].set_ylabel('Number of users')

# График 2: Распределение популярности альбомов (Long Tail)
item_counts[item_counts <= 50].hist(bins=25, ax=axes[1], color='coral', edgecolor='black')
axes[1].set_title('Distribution of album popularity (<= 50 ratings)')
axes[1].set_xlabel('The number of ratings for the album')
axes[1].set_ylabel('Number of albums')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150)
plt.show()
