# Personalized Content Discovery — Netflix Prize

**Team: The Strategeist** — Abhishek (22321003) · Rajat Arora (22321028) · IIT Roorkee

Recommendation system built for **Cult Open Projects 2026** on the [Netflix Prize dataset](https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data): collaborative filtering, matrix factorization, and a popularity-aware ranking blend, evaluated on **RMSE** and **MAP@10**.

## Results

| Model | RMSE ↓ | MAP@10 (held-out) ↑ |
|---|---|---|
| Popularity ranker | — | 0.0380 |
| Bias baseline (μ + bᵤ + bᵢ) | 0.9342 | — |
| Item-item CF (top-40 cosine) | 0.9016 | 0.0079 |
| Matrix factorization (64 factors) | **0.9009** | 0.0047 |
| **MF × popularity blend (α = 0.8)** | — | **0.0576 (+52% vs popularity)** |

**Headline finding:** the best rating predictors are the worst rankers — blending MF with log-popularity beats both ingredients, reproducing the central lesson of the original Netflix Prize.

## Methodology

- **Data:** `combined_data_1` subset (24M+ ratings, 470K+ users, 4,499 movies); users with ≥20 ratings. Set `FILES=[1,2,3,4]` in `src/config.py` for all 100.48M ratings.
- **Split:** per-user **temporal** — each user's last 20% of ratings (cap 10) held out as test. No leakage.
- **MAP@10:** full-catalog ranking minus train items (support ≥50); relevant = test rating ≥ 3.5; α tuned on validation users, reported on held-out users.
- **Explainability:** item-item similarities give a "because you loved X" reason per recommendation.

## Repository
├── dashboard/    Netflix-styled Streamlit app + pre-exported artifacts

├── reports/      technical report, slide deck, metrics.json, figures

├── src/          modular pipeline (data, models, evaluate, run_pipeline, recommend)

├── netflix_recsys_project.ipynb   end-to-end Colab notebook

└── requirements.txt

## Reproduce

```bash
pip install -r requirements.txt
python -m src.data          # download -> parse -> temporal split
python -m src.run_pipeline  # trains all models, writes reports/metrics.json
```

## Dashboard

```bash
streamlit run dashboard/app.py
```
Runs on pre-exported artifacts — no dataset download needed. Optional movie posters: add a free TMDB key to `.streamlit/secrets.toml` as `TMDB_API_KEY = "..."`.

Seeded (42) and reproducible end-to-end. Colab T4: ~2 min/epoch for MF.
