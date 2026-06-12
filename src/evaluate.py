"""Evaluation: RMSE for rating prediction, MAP@10 for ranking quality.

MAP@10 protocol (full-ranking, the harder and more honest setting):
  1. Candidates = the entire catalog minus the user's train items,
     restricted to movies with >= MIN_SUPPORT train ratings.
  2. Score every candidate, take the Top-10.
  3. Relevant = test items the user rated >= RELEVANCE_THRESHOLD (4-5 stars).
  4. AP@10 = sum_k P(k)*rel(k) / min(#relevant, 10); MAP@10 = mean over users.

Honest tuning: the blend weight alpha is grid-searched on one half of the eval
users (validation) and the final MAP@10 is reported only on the untouched half.
"""
import numpy as np
import torch

from . import config as C


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def ap_at_10(top10, relevant: set) -> float:
    hits, s = 0, 0.0
    for k, item in enumerate(top10, 1):
        if item in relevant:
            hits += 1
            s += hits / k
    return s / min(len(relevant), 10)


def relevance_sets(test):
    rel = test[test.rating >= C.RELEVANCE_THRESHOLD]
    return rel.groupby("u").i.apply(set)


def split_eval_users(rel_by_user, seed=C.SEED):
    """Sample eval users (>=1 relevant test item) and split into val/held-out halves."""
    users = rel_by_user.sample(min(C.MAP_EVAL_USERS, len(rel_by_user)),
                               random_state=seed).index.values
    shuf = np.random.RandomState(seed).permutation(users)
    half = len(shuf) // 2
    return shuf[:half], shuf[half:]


class BlendRanker:
    """Final ranker: score = MF prediction + alpha * log1p(popularity),
    candidates restricted to items with >= MIN_SUPPORT train ratings."""

    def __init__(self, mf_model, device, train, n_items, user_hist_fn):
        self.model = mf_model
        self.device = device
        self.user_hist = user_hist_fn
        self.pop = np.bincount(train.i.values, minlength=n_items).astype("float32")
        self.support = self.pop >= C.MIN_SUPPORT
        self._support_t = torch.tensor(self.support, device=device)
        self._logpop_t = torch.tensor(np.log1p(self.pop), dtype=torch.float32, device=device)
        self.alpha = 0.0

    @torch.no_grad()
    def top10(self, users, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        m = self.model
        P, Q = m.P.weight, m.Q.weight
        buw, biw = m.bu.weight.squeeze(1), m.bi.weight.squeeze(1)
        out = {}
        for s in range(0, len(users), 256):
            batch = users[s:s + 256]
            ub = torch.tensor(batch, dtype=torch.long, device=self.device)
            scores = m.mu + buw[ub].unsqueeze(1) + biw.unsqueeze(0) + P[ub] @ Q.T
            scores = scores + alpha * self._logpop_t.unsqueeze(0)
            scores[:, ~self._support_t] = -1e9
            for row, u in enumerate(batch):
                seen, _ = self.user_hist(u)
                scores[row, torch.tensor(seen, dtype=torch.long, device=self.device)] = -1e9
            for row, u in enumerate(batch):
                out[u] = scores[row].topk(10).indices.cpu().numpy()
        return out

    def top10_popularity(self, u):
        s = self.pop.copy()
        seen, _ = self.user_hist(u)
        s[seen] = -1
        s[~self.support] = -1
        top = np.argpartition(-s, 10)[:10]
        return top[np.argsort(-s[top])]

    def tune_alpha(self, val_users, rel_by_user, verbose=True):
        best, best_a = -1.0, 0.0
        for a in C.BLEND_ALPHAS:
            top = self.top10(val_users, alpha=a)
            m = float(np.mean([ap_at_10(top[u], rel_by_user[u]) for u in val_users]))
            if verbose:
                print(f"alpha={a:<4} | val MAP@10 = {m:.4f}")
            if m > best:
                best, best_a = m, a
        self.alpha = best_a
        return best_a

    def map10(self, users, rel_by_user, alpha=None):
        top = self.top10(users, alpha=alpha)
        return float(np.mean([ap_at_10(top[u], rel_by_user[u]) for u in users]))
