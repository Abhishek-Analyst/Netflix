"""End-to-end pipeline: reproduces every number in the report.

Run after `python -m src.data`:
    python -m src.run_pipeline
Writes reports/metrics.json.
"""
import json
import os

import numpy as np

from . import config as C
from . import evaluate as E
from .data import load_split
from .models.baseline import BiasBaseline
from .models.item_cf import ItemCF
from .models.mf import train_mf, predict


def main():
    train, test, u_index, i_index, titles = load_split()
    n_users, n_items = len(u_index), len(i_index)
    print(f"train {len(train):,} | test {len(test):,} | users {n_users:,} | movies {n_items:,}")

    # ---- Model 1: bias baseline ----
    base = BiasBaseline().fit(train, n_users, n_items)
    rmse_base = E.rmse(test.rating.values, base.predict(test.u.values, test.i.values))
    print(f"baseline RMSE: {rmse_base:.4f}")

    # ---- Model 2: item-item CF ----
    icf = ItemCF().fit(train, n_users, n_items, fallback=base)
    samp = test.sample(min(200_000, len(test)), random_state=C.SEED)
    preds = [icf.predict_one(u, i) for u, i in zip(samp.u.values, samp.i.values)]
    rmse_icf = E.rmse(samp.rating.values, preds)
    print(f"item-CF RMSE (sampled): {rmse_icf:.4f}")

    # ---- Model 3: matrix factorization ----
    model, device = train_mf(train, n_users, n_items)
    rmse_mf = E.rmse(test.rating.values, predict(model, device, test.u.values, test.i.values))
    print(f"MF RMSE: {rmse_mf:.4f}")

    # ---- Ranking evaluation ----
    rel_by_user = E.relevance_sets(test)
    val_u, hold_u = E.split_eval_users(rel_by_user)

    ranker = E.BlendRanker(model, device, train, n_items, icf.user_hist)
    alpha = ranker.tune_alpha(val_u, rel_by_user)

    map_pop = float(np.mean([E.ap_at_10(ranker.top10_popularity(u), rel_by_user[u]) for u in hold_u]))
    map_icf = float(np.mean([E.ap_at_10(icf.top10(u, ranker.support), rel_by_user[u]) for u in hold_u]))
    map_mf = ranker.map10(hold_u, rel_by_user, alpha=0.0)
    map_blend = ranker.map10(hold_u, rel_by_user)

    results = {
        "split": f"per-user temporal, last {int(C.TEST_FRACTION * 100)}% capped at {C.TEST_CAP}",
        "relevance": f"rating >= {C.RELEVANCE_THRESHOLD}",
        "candidate_pool": f"movies with >= {C.MIN_SUPPORT} train ratings, train items masked",
        "blend_alpha": alpha,
        "RMSE": {
            "bias_baseline": round(rmse_base, 4),
            "item_cf": round(rmse_icf, 4),
            "matrix_factorization": round(rmse_mf, 4),
        },
        "MAP@10_heldout": {
            "popularity": round(map_pop, 4),
            "item_cf": round(map_icf, 4),
            "mf_pure": round(map_mf, 4),
            "mf_pop_blend": round(map_blend, 4),
        },
    }
    print(json.dumps(results, indent=2))
    os.makedirs(C.REPORTS_DIR, exist_ok=True)
    with open(os.path.join(C.REPORTS_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
