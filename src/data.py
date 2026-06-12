"""Data pipeline: download -> parse -> filter -> temporal train/test split.

Run:  python -m src.data
Produces: data/train.parquet, data/test.parquet, data/index.npz, data/titles.csv
"""
import os
import gc
import numpy as np
import pandas as pd

from . import config as C


def download():
    import kagglehub
    return kagglehub.dataset_download("netflix-inc/netflix-prize-data")


def parse_file(fp: str) -> pd.DataFrame:
    """Vectorized parse of Netflix Prize combined_data_*.txt.

    Raw format: a 'MOVIEID:' header line followed by 'user,rating,date' rows.
    Rows where the rating column is NaN are movie headers -> forward-fill.
    """
    df = pd.read_csv(fp, header=None, names=["user", "rating", "date"])
    is_header = df["rating"].isna()
    df["movie"] = df["user"].where(is_header).str.rstrip(":").ffill().astype("int32")
    df = df.loc[~is_header].copy()
    df["user"] = df["user"].astype("int32")
    df["rating"] = df["rating"].astype("int8")
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    return df[["user", "movie", "rating", "date"]]


def load_titles(data_path: str) -> pd.DataFrame:
    """movie_titles.csv is latin-1 encoded and titles may contain commas."""
    rows = []
    with open(os.path.join(data_path, "movie_titles.csv"), encoding="ISO-8859-1") as f:
        for line in f:
            mid, year, title = line.strip().split(",", 2)
            rows.append((int(mid), year, title))
    return pd.DataFrame(rows, columns=["movie", "year", "title"])


def temporal_split(df: pd.DataFrame):
    """Per-user temporal split: the last TEST_FRACTION of each user's ratings
    (sorted by date, capped at TEST_CAP) are held out as test.
    This predicts the *future* from the *past* -- no leakage."""
    df = df.sort_values(["u", "date"], kind="mergesort").reset_index(drop=True)
    pos_from_end = df.groupby("u").cumcount(ascending=False)
    user_n = df.groupby("u")["u"].transform("size")
    n_test = np.minimum((user_n * C.TEST_FRACTION).astype(int), C.TEST_CAP).clip(lower=1)
    is_test = pos_from_end < n_test
    return df[~is_test].copy(), df[is_test].copy()


def build():
    os.makedirs(C.SPLIT_DIR, exist_ok=True)
    data_path = download()

    parts = []
    for i in C.FILES:
        fp = os.path.join(data_path, f"combined_data_{i}.txt")
        print(f"parsing {fp} ...")
        parts.append(parse_file(fp))
        gc.collect()
    ratings = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    print(f"{len(ratings):,} ratings | {ratings.user.nunique():,} users | {ratings.movie.nunique():,} movies")

    # filter thin users
    upc = ratings.groupby("user").size()
    keep = upc[upc >= C.MIN_USER_RATINGS].index
    df = ratings[ratings.user.isin(keep)].copy()
    del ratings
    gc.collect()

    # contiguous ids
    df["u"], u_index = pd.factorize(df["user"])
    df["i"], i_index = pd.factorize(df["movie"])

    train, test = temporal_split(df)
    print(f"train: {len(train):,} | test: {len(test):,}")

    train.to_parquet(os.path.join(C.SPLIT_DIR, "train.parquet"))
    test.to_parquet(os.path.join(C.SPLIT_DIR, "test.parquet"))
    np.savez(os.path.join(C.SPLIT_DIR, "index.npz"),
             u_index=u_index.values, i_index=i_index.values)
    load_titles(data_path).to_csv(os.path.join(C.SPLIT_DIR, "titles.csv"), index=False)
    print("saved -> data/")


def load_split():
    train = pd.read_parquet(os.path.join(C.SPLIT_DIR, "train.parquet"))
    test = pd.read_parquet(os.path.join(C.SPLIT_DIR, "test.parquet"))
    idx = np.load(os.path.join(C.SPLIT_DIR, "index.npz"), allow_pickle=True)
    titles = pd.read_csv(os.path.join(C.SPLIT_DIR, "titles.csv")).set_index("movie")
    return train, test, idx["u_index"], idx["i_index"], titles


if __name__ == "__main__":
    build()
