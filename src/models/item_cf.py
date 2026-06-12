"""Model 2 -- item-item collaborative filtering.

Cosine similarity on mean-centered item vectors; top-K neighbour prediction.
The similarity matrix doubles as the explanation engine:
"recommended because you loved X" = nearest loved neighbour of the recommended item.
"""
import numpy as np
from scipy.sparse import csr_matrix

from .. import config as C


class ItemCF:
    def fit(self, train, n_users: int, n_items: int, fallback=None):
        """fallback: a fitted BiasBaseline used when a user has no positive neighbours."""
        self.fallback = fallback
        self.item_mean = train.groupby("i").rating.mean() \
            .reindex(range(n_items)).fillna(train.rating.mean()).values

        centered = (train.rating.values - self.item_mean[train.i]).astype("float32")
        X = csr_matrix((centered, (train.u, train.i)), shape=(n_users, n_items))

        Cmat = (X.T @ X).toarray()
        norms = np.sqrt(np.diag(Cmat))
        norms[norms == 0] = 1e-9
        self.sim = Cmat / np.outer(norms, norms)
        np.fill_diagonal(self.sim, 0)

        # per-user training history, CSR-style, for O(1) lookups
        order = np.argsort(train.u.values, kind="mergesort")
        self._tu = train.u.values[order]
        self._ti = train.i.values[order]
        self._tr = train.rating.values[order].astype("float32")
        self._starts = np.searchsorted(self._tu, np.arange(n_users))
        self._ends = np.searchsorted(self._tu, np.arange(n_users) + 1)
        return self

    def user_hist(self, u):
        s, e = self._starts[u], self._ends[u]
        return self._ti[s:e], self._tr[s:e]

    def predict_one(self, u, i):
        items_u, ratings_u = self.user_hist(u)
        s = self.sim[i, items_u]
        if len(s) > C.ITEMCF_TOPK:
            idx = np.argpartition(-s, C.ITEMCF_TOPK)[:C.ITEMCF_TOPK]
            s, items_u, ratings_u = s[idx], items_u[idx], ratings_u[idx]
        pos = s > 0
        if not pos.any():
            if self.fallback is not None:
                return float(self.fallback.predict(np.array([u]), np.array([i]))[0])
            return self.item_mean[i]
        s, items_u, ratings_u = s[pos], items_u[pos], ratings_u[pos]
        pred = self.item_mean[i] + np.dot(s, ratings_u - self.item_mean[items_u]) / s.sum()
        return float(np.clip(pred, 1, 5))

    def top10(self, u, support_mask):
        """Score the full catalog (within support_mask), mask seen items, return Top-10."""
        items_u, ratings_u = self.user_hist(u)
        dev = (ratings_u - self.item_mean[items_u]).astype("float32")
        num = dev @ self.sim[items_u, :]
        den = np.abs(self.sim[items_u, :]).sum(0) + 1e-8
        scores = self.item_mean + num / den
        scores[~support_mask] = -1e9
        scores[items_u] = -1e9
        top = np.argpartition(-scores, 10)[:10]
        return top[np.argsort(-scores[top])]

    def explain(self, rec_item, loved_items):
        """Return the loved item most similar to the recommendation."""
        return loved_items[int(np.argmax(self.sim[rec_item, loved_items]))]
