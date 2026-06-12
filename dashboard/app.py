"""Netflix-styled recommendation dashboard (Optional Task C).

    streamlit run dashboard/app.py

Expects dash_artifacts.npz and dash_movies.csv in the same folder.
Posters via the free TMDB API; key read from .streamlit/secrets.toml
(TMDB_API_KEY = "...") or the TMDB_API_KEY env var. Without a key the
dashboard works with styled placeholder cards.
This product uses the TMDB API but is not endorsed or certified by TMDB.
"""
import html
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "dash_artifacts.npz")
MOV = os.path.join(HERE, "dash_movies.csv")
METRICS = os.path.join(HERE, "..", "reports", "metrics.json")

st.set_page_config(page_title="Netflix RecSys", page_icon="\U0001F3AC",
                   layout="wide", initial_sidebar_state="collapsed")

# ---------------- Netflix-style CSS ----------------
st.markdown("""
<style>
.stApp { background:#141414; }
#MainMenu, footer, [data-testid="stSidebarCollapsedControl"] { visibility:hidden; }
.block-container { padding-top:2.4rem; max-width:1320px; }

.nf-logo { color:#E50914; font-weight:900; font-size:2.2rem; letter-spacing:2.5px;
           font-family:Arial,sans-serif; line-height:1.05; }
.nf-tag  { color:#8b8b8b; font-size:.85rem; margin-top:1px; }

.nf-h    { color:#fff; font-size:1.4rem; font-weight:700; margin:14px 0 0; }
.nf-subh { color:#9CA3AF; font-size:.86rem; margin:2px 0 4px; }

.nf-row  { display:flex; overflow-x:auto; gap:13px; padding:12px 4px 20px; }
.nf-row::-webkit-scrollbar { height:8px; }
.nf-row::-webkit-scrollbar-thumb { background:#3a3a3a; border-radius:4px; }
.nf-card { position:relative; flex:0 0 154px; width:154px; }
.nf-card img, .nf-ph {
  width:154px; height:226px; object-fit:cover; border-radius:7px; display:block;
  box-shadow:0 4px 16px rgba(0,0,0,.55); transition:transform .18s ease; }
.nf-card:hover img, .nf-card:hover .nf-ph { transform:scale(1.055); }
.nf-ph   { background:linear-gradient(165deg,#262626 0%,#181818 60%,#141414 100%);
           border:1px solid #2c2c2c;
           display:flex; flex-direction:column; align-items:center; justify-content:center;
           text-align:center; padding:14px; color:#d6d6d6; font-size:12.5px; font-weight:600;
           gap:8px; }
.nf-ph span { font-size:26px; }

.nf-rank { position:absolute; top:7px; left:7px; background:rgba(0,0,0,.8); color:#fff;
           font-weight:800; border-radius:4px; padding:2px 8px; font-size:13px;
           border-left:3px solid #E50914; }
.nf-hit  { position:absolute; top:7px; right:7px; background:#16A34A; color:#fff;
           font-weight:800; border-radius:4px; padding:2px 7px; font-size:11px; }
.nf-star { position:absolute; top:7px; right:7px; background:rgba(0,0,0,.8); color:#FFD75E;
           font-weight:800; border-radius:4px; padding:2px 7px; font-size:12px; }
.nf-score{ position:absolute; top:34px; left:7px; background:rgba(0,0,0,.8); color:#cfcfcf;
           border-radius:4px; padding:1px 7px; font-size:10.5px; }

.nf-title{ color:#fff; font-size:13px; font-weight:650; margin-top:7px; line-height:1.25;
           overflow:hidden; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; }
.nf-sub  { color:#8f949c; font-size:11px; margin-top:2px; line-height:1.3;
           overflow:hidden; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    z = np.load(ART)
    d = {k: z[k] for k in z.files}
    for key in ("P", "Q", "bu", "bi"):
        d[key] = d[key].astype("float32")
    d["logpop"] = np.log1p(d["pop"])
    movies = pd.read_csv(MOV)
    return d, movies


D, MOVIES = load()
MU, ALPHA0 = float(D["mu"]), float(D["alpha"])
TITLES = MOVIES["title"].values
YEARS = pd.to_numeric(MOVIES["year"], errors="coerce").fillna(0).astype(int).values
N_USERS = len(D["users"])


def label(i):
    return f"{TITLES[i]} ({YEARS[i]})" if YEARS[i] else str(TITLES[i])


def hist(k):
    s, e = D["hist_offsets"][k], D["hist_offsets"][k + 1]
    return D["hist_items"][s:e], D["hist_ratings"][s:e]


def relevant(k):
    s, e = D["rel_offsets"][k], D["rel_offsets"][k + 1]
    return set(D["rel_items"][s:e].tolist())


def recommend(k, alpha, n=10):
    seen, _ = hist(k)
    scores = MU + D["bu"][k] + D["bi"] + D["Q"] @ D["P"][k] + alpha * D["logpop"]
    scores[~D["support"]] = -np.inf
    scores[seen] = -np.inf
    top = np.argpartition(-scores, n)[:n]
    return top[np.argsort(-scores[top])], np.sort(scores[top])[::-1]


def explain(rec_item, loved_items):
    return loved_items[int(np.argmax(D["sim"][rec_item, loved_items]))]


# ---------------- TMDB posters (parallel, retry, success-only cache) ----------------
def _tmdb_key():
    k = os.environ.get("TMDB_API_KEY", "")
    if not k:
        try:
            k = st.secrets.get("TMDB_API_KEY", "")
        except Exception:
            k = ""
    return k


_EDITION = re.compile(r":\s*(special|collector'?s|platinum|gold|limited|widescreen|extended|"
                      r"ultimate|bonus material|2[ -]disc).*$", re.I)
_SEASON = re.compile(r":\s*(season|series|vol\.?|volume)\s*\d+.*$", re.I)
_PAREN = re.compile(r"\s*\((widescreen|fullscreen|full-screen|pan & scan|theatrical.*?|unrated.*?)\)\s*", re.I)


def clean_title(t: str) -> str:
    t = _PAREN.sub(" ", str(t))
    t = _SEASON.sub("", t)
    t = _EDITION.sub("", t)
    return t.strip(" :-")


@st.cache_resource
def _poster_cache():
    return {}


def _search_one(session, key, i):
    q = clean_title(TITLES[i])
    year = int(YEARS[i])
    tries = ([{"query": q, "year": year}] if year else []) + [{"query": q}]
    for params in tries:
        try:
            r = session.get("https://api.themoviedb.org/3/search/movie",
                            params={"api_key": key, "include_adult": "false", **params},
                            timeout=8)
            if r.ok:
                res = r.json().get("results") or []
                if res and res[0].get("poster_path"):
                    return i, "https://image.tmdb.org/t/p/w342" + res[0]["poster_path"]
        except Exception:
            continue
    return i, None


def get_posters(item_ids, key):
    """Fetch posters in parallel. Only successes are cached, so transient
    network failures are retried automatically on the next interaction."""
    if not key:
        return {}
    cache = _poster_cache()
    missing = [int(i) for i in dict.fromkeys(int(x) for x in item_ids) if int(i) not in cache]
    if missing:
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        s = requests.Session()
        s.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=0.4),
                                        pool_maxsize=10))
        with ThreadPoolExecutor(max_workers=8) as ex:
            for i, url in ex.map(lambda i: _search_one(s, key, i), missing):
                if url:
                    cache[i] = url
    return {int(i): cache[int(i)] for i in item_ids if int(i) in cache}


TMDB_KEY = _tmdb_key()


# ---------------- card rendering ----------------
def card(i, posters, rank=None, hit=False, star=None, sub=None, score=None):
    t = html.escape(label(i))
    url = posters.get(int(i))
    img = (f'<img src="{url}" loading="lazy">' if url
           else f'<div class="nf-ph"><span>\U0001F3AC</span>{html.escape(clean_title(TITLES[i]))}</div>')
    badges = ""
    if rank is not None:
        badges += f'<div class="nf-rank">{rank}</div>'
    if hit:
        badges += '<div class="nf-hit">\u2713 HIT</div>'
    elif star is not None:
        badges += f'<div class="nf-star">\u2605 {star}</div>'
    if score is not None:
        badges += f'<div class="nf-score">score {score:.2f}</div>'
    subline = f'<div class="nf-sub">{html.escape(sub)}</div>' if sub else ""
    return f'<div class="nf-card">{img}{badges}<div class="nf-title">{t}</div>{subline}</div>'


def row(cards_html):
    st.markdown(f'<div class="nf-row">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def section(title, subtitle=None):
    st.markdown(f'<div class="nf-h">{html.escape(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="nf-subh">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


# ---------------- header ----------------
hc1, hc2, hc3, hc4 = st.columns([2.1, 2.7, 1.05, 1.05], vertical_alignment="center")
with hc1:
    st.markdown('<div class="nf-logo">RECSYS</div>'
                '<div class="nf-tag">personalized content discovery \u00b7 Netflix Prize</div>',
                unsafe_allow_html=True)
if "k" not in st.session_state:
    st.session_state.k = 0
with hc3:
    if st.button("\U0001F3B2 Random", use_container_width=True):
        st.session_state.k = int(np.random.randint(N_USERS))
with hc4:
    with st.popover("\u2699\ufe0e Blend \u03b1", use_container_width=True):
        alpha = st.slider("Personalized \u2194 Popular", 0.0, 3.2, ALPHA0, 0.1,
                          help=f"0 = pure MF personalization. \u03b1 = {ALPHA0} was tuned on "
                               "validation users; watch Top Picks shift as you move it.")
with hc2:
    k = st.selectbox("Profile", range(N_USERS), index=st.session_state.k,
                     format_func=lambda i: f"User {D['users_orig'][i]}",
                     label_visibility="collapsed")

tab_rec, tab_sim, tab_perf = st.tabs(["Home", "More Like This", "Model Performance"])

# ---------------- tab 1: Netflix home ----------------
with tab_rec:
    items_u, ratings_u = hist(k)
    order = np.argsort(-ratings_u)
    loved = items_u[order[:5]]
    rel = relevant(k)

    with st.spinner("Building your homepage..."):
        top, scores = recommend(k, alpha)
        hits = [i in rel for i in top]
        h_show = [int(items_u[j]) for j in order[:10]]
        posters = get_posters(list(top) + h_show, TMDB_KEY)

    section(f"Top Picks for User {D['users_orig'][k]}",
            "ranked by MF \u00d7 popularity blend \u00b7 \u2713 HIT = confirmed 4-5\u2605 "
            "in this user's held-out test ratings")
    row([card(i, posters, rank=r + 1, hit=h, score=s,
              sub=f"because you loved {clean_title(TITLES[explain(i, loved)])}")
         for r, (i, h, s) in enumerate(zip(top, hits, scores))])
    if any(hits):
        st.success(f"{sum(hits)} of 10 recommendations confirmed relevant in held-out test data.")

    section("Your Top Rated", f"{len(items_u)} ratings in training history")
    row([card(items_u[j], posters, star=int(ratings_u[j])) for j in order[:10]])

    if TMDB_KEY and len(posters) < (len(top) + len(h_show)) / 2:
        st.caption("\u26a0\ufe0e Posters not loading? Some ISPs block TMDB image servers \u2014 "
                   "try another network/VPN, or just interact again (failed fetches retry).")
    st.caption("Posters by TMDB \u2014 this product uses the TMDB API but is not endorsed "
               "or certified by TMDB." if TMDB_KEY else
               "Add TMDB_API_KEY to .streamlit/secrets.toml to enable posters.")

# ---------------- tab 2: similar movies ----------------
with tab_sim:
    valid = np.where(D["support"])[0]
    pick = st.selectbox("Pick a title", valid, format_func=label)
    s = D["sim"][pick].astype("float32").copy()
    s[~D["support"]] = -np.inf
    s[pick] = -np.inf
    top = np.argpartition(-s, 10)[:10]
    top = top[np.argsort(-s[top])]
    with st.spinner("Finding similar titles..."):
        posters = get_posters(list(top), TMDB_KEY)
    section(f"More like {clean_title(TITLES[pick])}",
            "item-item cosine similarity \u2014 the engine behind \u201cbecause you loved X\u201d")
    row([card(i, posters, rank=r + 1,
              sub=f"similarity {s[i]:.3f} \u00b7 {int(D['pop'][i]):,} ratings")
         for r, i in enumerate(top)])

# ---------------- tab 3: model performance ----------------
with tab_perf:
    fallback = {
        "split": "per-user temporal, last 20% capped at 10",
        "relevance": "rating >= 3.5",
        "candidate_pool": "movies with >= 50 train ratings, train items masked",
        "blend_alpha": 0.8,
        "RMSE": {"bias_baseline": 0.9342, "item_cf": 0.9016, "matrix_factorization": 0.9009},
        "MAP@10_heldout": {"popularity": 0.038, "item_cf": 0.0079,
                           "mf_pure": 0.0047, "mf_pop_blend": 0.0576},
    }
    try:
        with open(METRICS) as f:
            m = json.load(f)
    except OSError:
        m = fallback

    section("Evaluation summary")
    a, b = st.columns(2)
    with a:
        st.markdown("**RMSE \u2014 lower is better**")
        st.bar_chart(pd.Series(m["RMSE"]), color="#E50914")
    with b:
        st.markdown("**MAP@10 (held-out) \u2014 higher is better**")
        st.bar_chart(pd.Series(m["MAP@10_heldout"]), color="#E50914")
    st.markdown(
        f"- Split: `{m['split']}`\n"
        f"- Relevance: `{m['relevance']}`\n"
        f"- Candidate pool: `{m['candidate_pool']}` "
        f"({int(D['support'].sum())} of {len(TITLES)} movies)\n"
        f"- Blend \u03b1: `{m['blend_alpha']}` (tuned on validation users, reported on held-out)\n\n"
        "**Key finding:** the best rating predictors are the worst rankers \u2014 "
        "blending MF with log-popularity lifts MAP@10 by **+52%** over the popularity baseline.")