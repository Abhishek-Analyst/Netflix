"""Top-10 recommendation demo with item-similarity explanations.

Run after the pipeline:  python -m src.recommend --user 12345
Prints the user's top-rated history, the Top-10 from the blend ranker,
and a "because you loved X" explanation per recommendation.
"""
import argparse

import numpy as np

from . import config as C
from . import evaluate as E
from .data import load_split
from .models.baseline import BiasBaseline
from .models.item_cf import ItemCF
from .models.mf import train_mf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", type=int, default=None, help="internal user id (0..n_users-1)")
    ap.add_argument("--alpha", type=float, default=0.8, help="blend weight")
    args = ap.parse_args()

    train, test, u_index, i_index, titles = load_split()
    n_users, n_items = len(u_index), len(i_index)

    base = BiasBaseline().fit(train, n_users, n_items)
    icf = ItemCF().fit(train, n_users, n_items, fallback=base)
    model, device = train_mf(train, n_users, n_items, verbose=False)
    ranker = E.BlendRanker(model, device, train, n_items, icf.user_hist)
    ranker.alpha = args.alpha

    rng = np.random.RandomState(C.SEED)
    u = args.user if args.user is not None else int(rng.randint(n_users))

    def title(i):
        row = titles.loc[i_index[i]]
        return f"{row.title} ({row.year})"

    items_u, ratings_u = icf.user_hist(u)
    loved = items_u[np.argsort(-ratings_u)[:5]]

    print("=" * 70)
    print(f"USER {u} (original id {u_index[u]})")
    print("Top-rated history:")
    for i in loved:
        print(f"  {ratings_u[items_u == i][0]:.0f}*  {title(i)}")

    print("Top-10 recommendations (MF x popularity blend):")
    for rank, i in enumerate(ranker.top10(np.array([u]))[u], 1):
        because = icf.explain(i, loved)
        print(f"  {rank:2d}. {title(i):55s} | because you loved: {title(because)}")


if __name__ == "__main__":
    main()
