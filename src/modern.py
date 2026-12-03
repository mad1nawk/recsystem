import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .baselines import Base


class HSTULayer(nn.Module):
    def __init__(self, d, heads, dropout, max_len):
        super().__init__()
        self.h, self.dh, self.max_len = heads, d // heads, max_len
        self.norm_in = nn.LayerNorm(d)
        self.f1 = nn.Linear(d, 4 * d)
        self.norm_av = nn.LayerNorm(d)
        self.f2 = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.rab = nn.Parameter(torch.zeros(heads, 2 * max_len - 1))

    def rel_bias(self, L):
        idx = torch.arange(L, device=self.rab.device)
        rel = idx[None, :] - idx[:, None] + self.max_len - 1
        return self.rab[:, rel]

    def forward(self, x, mask):
        B, L, d = x.shape
        y = F.silu(self.f1(self.norm_in(x)))
        u, v, q, k = y.chunk(4, dim=-1)
        split = lambda t: t.reshape(B, L, self.h, self.dh).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)
        a = F.silu(q @ k.transpose(-1, -2) + self.rel_bias(L))
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=x.device))
        valid = causal[None, None] & mask[:, None, None, :]
        a = a.masked_fill(~valid, 0.0) / L
        av = (a @ v).transpose(1, 2).reshape(B, L, d)
        out = self.f2(self.drop(self.norm_av(av) * u))
        return x + out


class MiniHSTU(nn.Module):
    def __init__(self, n_items, d=128, heads=4, layers=3, max_len=50, dropout=0.1):
        super().__init__()
        self.max_len = max_len
        self.emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.emb.weight.data[0] = 0.0

        self.layers = nn.ModuleList([
            HSTULayer(d, heads, dropout, max_len) for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def encode(self, seq):
        mask = seq != 0
        x = self.drop(self.emb(seq))
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

    def item_logits(self, h):
        return h @ self.emb.weight[1:].T


def user_sequences(df):
    d = df.sort_values(['u', 'ts'])
    return d.groupby('u')['i'].apply(lambda s: (s.values + 1).tolist()).to_dict()


def make_batch(seqs, users, max_len):
    B = len(users)
    X = np.zeros((B, max_len), dtype=np.int64)
    Y = np.zeros(B, dtype=np.int64)

    for b, u in enumerate(users):
        s = seqs[u]
        if len(s) < 2:
            continue
        window = s[-(max_len + 1):]
        inp = window[:-1]
        tgt = window[-1]

        X[b, -len(inp):] = inp
        Y[b] = tgt

    return torch.from_numpy(X), torch.from_numpy(Y)


class MiniHSTURecommender(Base):
    def __init__(self, d=128, heads=4, layers=3, max_len=50, epochs=150, bs=64,
                 lr=3e-4, device=None, seed=42, warmup_epochs=5,
                 grad_clip=1.0, dropout=0.1, patience=20):
        self.cfg = dict(d=d, heads=heads, layers=layers, max_len=max_len, dropout=dropout)
        self.epochs, self.bs, self.lr, self.seed = epochs, bs, lr, seed
        self.warmup_epochs = warmup_epochs
        self.grad_clip = grad_clip
        self.patience = patience
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    def fit(self, df, n_users, n_items):
        super().fit(df, n_users, n_items)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.seqs = user_sequences(df)
        self.seqs = {u: s for u, s in self.seqs.items() if len(s) >= 2}

        self.net = MiniHSTU(n_items, **self.cfg).to(self.device)

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)

        total_steps = self.epochs * (len(self.seqs) // self.bs + 1)
        warmup_steps = self.warmup_epochs * (len(self.seqs) // self.bs + 1)

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + np.cos(np.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

        users = np.array(sorted(self.seqs.keys()))
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None

        for ep in range(self.epochs):
            self.net.train()
            np.random.shuffle(users)
            total, steps = 0.0, 0

            for s in range(0, len(users), self.bs):
                batch_users = users[s:s + self.bs]
                X, Y = make_batch(self.seqs, batch_users, self.cfg['max_len'])
                X, Y = X.to(self.device), Y.to(self.device)

                h = self.net.encode(X)[:, -1, :]  # берем только последний токен: [B, d]
                logits = self.net.item_logits(h)

                # Явное приведение типов и фильтрация
                valid = Y > 0
                if valid.sum() == 0:
                    continue

                # Ключевое исправление: .long() для target
                target = (Y[valid] - 1).long()
                loss = F.cross_entropy(logits[valid], target)

                opt.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)

                opt.step()
                scheduler.step()

                total += loss.item()
                steps += 1

            if steps > 0:
                avg_loss = total / steps
                print(f'epoch {ep + 1}/{self.epochs}: loss={avg_loss:.4f}, lr={scheduler.get_last_lr()[0]:.2e}')

                if avg_loss < best_val_loss - 1e-4:
                    best_val_loss = avg_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        print(f'Early stopping at epoch {ep + 1}')
                        break

        if best_state is not None:
            self.net.load_state_dict(best_state)

        self.net.eval()
        return self

    def set_history(self, df, n_users, n_items):
        Base.fit(self, df, n_users, n_items)
        self.seqs = user_sequences(df)
        self.seqs = {u: s for u, s in self.seqs.items() if len(s) >= 2}
        return self

    @torch.no_grad()
    def score(self, u):
        L = self.cfg['max_len']
        s = self.seqs.get(u, [])[-L:]
        x = torch.zeros(1, L, dtype=torch.long, device=self.device)
        if s:
            x[0, -len(s):] = torch.tensor(s, device=self.device)
        h = self.net.encode(x)[:, -1, :]
        return self.net.item_logits(h)[0].cpu().numpy()