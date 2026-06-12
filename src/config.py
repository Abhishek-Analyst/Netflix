"""Central configuration for the Netflix Prize recommendation pipeline."""

# ---- data ----
FILES = [1]                  # which combined_data_*.txt files to parse; [1,2,3,4] = full 100.48M
MIN_USER_RATINGS = 20        # keep users with at least this many ratings
TEST_FRACTION = 0.2          # per-user temporal split: fraction of most-recent ratings -> test
TEST_CAP = 10                # ... capped at this many ratings per user
SEED = 42

# ---- evaluation ----
RELEVANCE_THRESHOLD = 3.5    # PS mandate: rating >= 3.5 is "relevant" for MAP@10
MIN_SUPPORT = 50             # candidate pool: movies with >= this many train ratings
MAP_EVAL_USERS = 3000        # sampled test users for MAP@10

# ---- bias baseline ----
LAMBDA_BASELINE = 10.0

# ---- item-item CF ----
ITEMCF_TOPK = 40

# ---- matrix factorization ----
MF_FACTORS = 64
MF_MAX_EPOCHS = 12
MF_LR = 5e-3
MF_L2 = 0.02                 # explicit L2 on embeddings and biases
MF_PATIENCE = 2              # early stopping patience (epochs)
MF_VAL_FRACTION = 0.02       # fraction of train carved out for early stopping
BATCH_SIZE = 8192

# ---- blend ranker ----
BLEND_ALPHAS = [0, 0.2, 0.4, 0.8, 1.6, 3.2]   # grid searched on validation users

# ---- paths ----
RATINGS_PARQUET = "data/ratings.parquet"
SPLIT_DIR = "data"
REPORTS_DIR = "reports"
