"""Model 1 -- regularized bias baseline:  r_hat = mu + b_u + b_i.

The honesty check: any sophisticated model must beat this to justify its complexity.
"""
import numpy as np

from .. import config as C


class BiasBaseline:
    def fit(self, train, n_users: int, n_items: int):
        lam = C.LAMBDA_BASELINE
        self.mu = float(train.rating.mean())

        g_i = train.groupby("i").rating
        self.b_i = ((g_i.sum() - g_i.size() * self.mu) / (lam + g_i.size())) \
            .reindex(range(n_items)).fillna(0).values

        res = train.rating.values - self.mu - self.b_i[train.i]
        tmp = train[["u"]].copy()
        tmp["res"] = res
        g_u = tmp.groupby("u").res
        self.b_u = (g_u.sum() / (lam + g_u.size())) \
            .reindex(range(n_users)).fillna(0).values
        return self

    def predict(self, u, i):
        return np.clip(self.mu + self.b_u[u] + self.b_i[i], 1, 5)
