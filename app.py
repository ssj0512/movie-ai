import os
import gc
import ast
import re
import html
import warnings
import requests
import pandas as pd
import numpy as np
import streamlit as st

from rapidfuzz import process, fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="AI 영화 추천 시스템",
    page_icon="🎬",
    layout="wide"
)

# ============================================================
# 1. 기본 설정 및 GitHub Releases 데이터 경로
# ============================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CSV_URL = "https://github.com/ssj0512/movie-ai/releases/download/v1.0/movie_data_40k_13th.csv"
NPY_URL = "https://github.com/ssj0512/movie-ai/releases/download/v1.0/semantic_embeddings_40k_13th.npy"

PROCESSED_CSV = "movie_data_40k_13th.csv"
EMBEDDING_NPY = "semantic_embeddings_40k_13th.npy"

KEYWORD_WEIGHT = 0.20
SEMANTIC_WEIGHT = 0.80
GENRE_BONUS = 0.05
TOP_RECOMMENDATIONS = 10

POSTER_BASE_URL = "https://image.tmdb.org/t/p/w342"
TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_PROVIDER_URL = "https://api.themoviedb.org/3/movie/{movie_id}/watch/providers"
FUZZY_THRESHOLD = 70

NEEDED_COLS = {
    "title", "overview", "genres_list", "keywords_list",
    "overview_keywords", "all_keywords", "ott_providers",
    "release_date", "tmdb_release_date", "tmdb_vote_average",
    "vote_average", "tmdb_id", "poster_url", "poster_path"
}

try:
    TMDB_API_KEY = st.secrets.get("TMDB_API_KEY", os.environ.get("TMDB_API_KEY", ""))
except Exception:
    TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "")


# ============================================================
# 2. 데이터 파싱 및 초경량 시스템 초기화
# ============================================================

def parse_list_field(text):
    if pd.isna(text):
        return []
    text_str = str(text).strip()
    if not text_str or text_str.lower() == "nan":
        return []
    if text_str.startswith("["):
        try:
            data = ast.literal_eval(text_str)
            if isinstance(data, list):
                result = []
                for item in data:
                    if isinstance(item, dict) and "name" in item:
                        result.append(str(item["name"]).strip())
                    elif isinstance(item, str) and item.strip():
                        result.append(item.strip())
                return result
        except Exception:
            pass
    sep = "|" if "|" in text_str else ","
    return [part.strip() for part in text_str.split(sep) if part.strip()]


def download_file_if_needed(url, filename):
    if not os.path.exists(filename):
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(filename, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)


@st.cache_resource(show_spinner="AI 문장 임베딩 모델을 불러오는 중입니다...")
def get_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


@st.cache_resource(show_spinner="4만 편 영화 데이터를 불러오는 중입니다...")
def load_system():
    download_file_if_needed(CSV_URL, PROCESSED_CSV)
    download_file_if_needed(NPY_URL, EMBEDDING_NPY)

    movies = pd.read_csv(PROCESSED_CSV, usecols=lambda c: c in NEEDED_COLS)
    for list_col in ["genres_list", "keywords_list", "overview_keywords", "all_keywords"]:
        if list_col in movies.columns:
            movies[list_col] = movies[list_col].apply(parse_list_field)
        else:
            movies[list_col] = [[] for _ in range(len(movies))]

    if "ott_providers" not in movies.columns:
        movies["ott_providers"] = ""
    movies["ott_providers"] = movies["ott_providers"].fillna("").astype(str)
    movies["overview"] = movies["overview"].fillna("").astype(str)
    movies["title"] = movies["title"].fillna("").astype(str)
    movies["keyword_text"] = movies["all_keywords"].apply(lambda x: " ".join(x).lower())

    # 4만 편 임베딩을 float16으로 압축하여 RAM 점유율 절반 축소
    semantic_embeddings = np.load(EMBEDDING_NPY).astype(np.float16)

    ov_vec = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=30000,
        sublinear_tf=True,
        min_df=2,
        max_df=0.90,
        dtype=np.float32
    )
    ov_mat = ov_vec.fit_transform(movies["overview"])
    ov_feat = ov_vec.get_feature_names_out()
    del ov_vec

    kw_vec = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=40000,
        sublinear_tf=True,
        dtype=np.float32
    )
    kw_mat = kw_vec.fit_transform(movies["keyword_text"])

    g_enc = MultiLabelBinarizer()
    g_mat = g_enc.fit_transform(movies["genres_list"]).astype(np.float32)
    g_norms = np.linalg.norm(g_mat, axis=1, keepdims=True)
    g_norms[g_norms == 0] = 1.0
    g_mat = g_mat / g_norms
    del g_enc, g_norms

    # 필터 연산용 연도·평점 배열 사전 추출
    r_dates = movies["tmdb_release_date"].fillna("") if "tmdb_release_date" in movies.columns else pd.Series([""] * len(movies))
    fallback_dates = movies["release_date"].fillna("") if "release_date" in movies.columns else pd.Series([""] * len(movies))
    merged_dates = r_dates.where(r_dates.astype(str).str.strip() != "", fallback_dates).astype(str)
    years_arr = np.array([int(d[:4]) if len(d) >= 4 and d[:4].isdigit() else 0 for d in merged_dates], dtype=np.int32)

    r_vals = movies["tmdb_vote_average"] if "tmdb_vote_average" in movies.columns else (
        movies["vote_average"] if "vote_average" in movies.columns else pd.Series([0.0] * len(movies))
    )
    ratings_arr = pd.to_numeric(r_vals, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

    title_list = movies["title"].tolist()
    gc.collect()

    return (
        movies,
        semantic_embeddings,
        ov_mat,
        ov_feat,
        kw_vec,
        kw_mat,
        g_mat,
        years_arr,
        ratings_arr,
        title_list
    )


(
    movies,
    semantic_embeddings,
    overview_matrix,
    overview_features,
    keyword_vectorizer,
    keyword_matrix,
    genre_matrix,
    years_arr,
    ratings_arr,
    title_list
) = load_system()


# ============================================================
# 3. TMDB 포스터 및 한국(KR) OTT 조회 (전 사용자 공용 캐싱)
# ============================================================

def fetch_kr_ott_providers(tmdb_id):
    if not tmdb_id or not TMDB_API_KEY:
        return "정보 없음"
    try:
        clean_id = str(int(float(str(tmdb_id))))
    except Exception:
        return "정보 없음"

    url = TMDB_PROVIDER_URL.format(movie_id=clean_id)
    try:
        resp = requests.get(url, params={"api_key": TMDB_API_KEY}, timeout=6)
        if resp.status_code != 200:
            return "정보 없음"
        kr_data = resp.json().get("results", {}).get("KR", {})
        flatrate = kr_data.get("flatrate", [])
        if flatrate:
            names = [p.get("provider_name", "") for p in flatrate if p.get("provider_name")]
            return ", ".join(dict.fromkeys(names))
        return "스트리밍 미제공"
    except Exception:
        return "정보 없음"


@st.cache_data(max_entries=500, show_spinner=False)
def get_movie_info(movie_index):
    row = movies.iloc[movie_index]
    title = str(row["title"]).strip()
    release_date = str(row.get("release_date", "")).strip()
    if release_date.lower() == "nan":
        release_date = ""

    try:
        base_rating = float(row.get("tmdb_vote_average", 0) or row.get("vote_average", 0) or 0)
    except Exception:
        base_rating = 0.0

    raw_tmdb_id = str(row.get("tmdb_id", "")).strip()
    if raw_tmdb_id.lower() in ["", "nan", "none"]:
        raw_tmdb_id = ""

    saved_ott = str(row.get("ott_providers", "")).strip()
    if saved_ott.lower() in ["", "nan", "none"]:
        saved_ott = ""

    info = {
        "title": title,
        "poster_url": "",
        "release_date": release_date,
        "year": release_date[:4] if len(release_date) >= 4 else "정보 없음",
        "rating": base_rating,
        "overview": str(row["overview"]),
        "tmdb_id": raw_tmdb_id or None,
        "ott": saved_ott
    }

    existing_url = str(row.get("poster_url", "")).strip()
    existing_path = str(row.get("poster_path", "")).strip()

    if existing_url.startswith("https://"):
        info["poster_url"] = existing_url
    elif existing_path.startswith("/"):
        info["poster_url"] = POSTER_BASE_URL + existing_path

    if TMDB_API_KEY and (not info["poster_url"] or not info["tmdb_id"] or info["rating"] == 0.0):
        try:
            response = requests.get(
                TMDB_SEARCH_URL,
                params={"api_key": TMDB_API_KEY, "query": title, "language": "en-US"},
                timeout=8
            )
            response.raise_for_status()
            results = response.json().get("results", [])

            if results:
                target_title = re.sub(r"[^a-z0-9]", "", title.lower())
                target_year = release_date[:4]
                best_result = None
                best_score = -1

                for result in results:
                    result_title = re.sub(r"[^a-z0-9]", "", str(result.get("title", "")).lower())
                    score = fuzz.ratio(target_title, result_title)
                    result_year = str(result.get("release_date", ""))[:4]
                    if target_year and result_year == target_year:
                        score += 15
                    if score > best_score:
                        best_score = score
                        best_result = result

                if best_result:
                    if best_result.get("poster_path"):
                        info["poster_url"] = POSTER_BASE_URL + best_result["poster_path"]
                    if best_result.get("release_date"):
                        info["release_date"] = str(best_result["release_date"])
                        info["year"] = info["release_date"][:4]
                    api_rating = float(best_result.get("vote_average", 0) or 0)
                    if api_rating > 0:
                        info["rating"] = api_rating
                    info["tmdb_id"] = best_result.get("id")
        except Exception:
            pass

    if not info["ott"]:
        info["ott"] = fetch_kr_ott_providers(info["tmdb_id"]) if TMDB_API_KEY else "정보 없음"

    return info


# ============================================================
# 4. 고속 필터링 & 캐싱된 추천 연산 엔진
# ============================================================

def apply_filters_to_scores(scores_array, min_year=1900, min_rating=0.0):
    if min_year and min_year > 1900:
        scores_array[years_arr < min_year] = -1.0
    if min_rating and min_rating > 0.0:
        scores_array[ratings_arr < min_rating] = -1.0
    return scores_array


@st.cache_data(max_entries=200, show_spinner=False)
def recommend_similar_cached(idx, min_year, min_rating):
    keyword_scores = keyword_matrix.dot(keyword_matrix[idx].T).toarray().ravel()
    semantic_scores = np.dot(semantic_embeddings, semantic_embeddings[idx].astype(np.float32))
    genre_scores = genre_matrix @ genre_matrix[idx]

    final_scores = KEYWORD_WEIGHT * keyword_scores + SEMANTIC_WEIGHT * semantic_scores + GENRE_BONUS * genre_scores
    final_scores[idx] = -1.0
    final_scores = apply_filters_to_scores(final_scores, min_year, min_rating)

    valid_indices = np.where(final_scores > 0)[0]
    if len(valid_indices) == 0:
        return [], {}, {}

    top_indices = valid_indices[np.argsort(final_scores[valid_indices])[::-1]][:TOP_RECOMMENDATIONS].tolist()
    score_dict = {i: float(final_scores[i]) for i in top_indices}
    reason_dict = {}
    base_genres = set(movies.iloc[idx]["genres_list"])
    for i in top_indices:
        common_g = list(base_genres & set(movies.iloc[i]["genres_list"]))
        g_str = f"공통 장르: {', '.join(common_g[:3])} | " if common_g else ""
        reason_dict[i] = f"{g_str}의미 유사도 {semantic_scores[i]*100:.1f}% · 키워드 {keyword_scores[i]*100:.1f}%"
    return top_indices, score_dict, reason_dict


@st.cache_data(max_entries=200, show_spinner=False)
def recommend_keyword_cached(expanded_tuple, min_year, min_rating):
    expanded = list(expanded_tuple)
    query_text = " ".join(expanded)

    q_kw_vec = keyword_vectorizer.transform([query_text])
    kw_scores = keyword_matrix.dot(q_kw_vec.T).toarray().ravel()
    q_emb = get_embedding_model().encode([query_text], convert_to_numpy=True, normalize_embeddings=True)[0].astype(np.float32)
    sem_scores = np.dot(semantic_embeddings, q_emb)
    direct_scores = np.array([
        sum(1 for term in expanded if term in txt) / len(expanded)
        for txt in movies["keyword_text"]
    ], dtype=np.float32)

    final_scores = 0.35 * kw_scores + 0.45 * sem_scores + 0.20 * direct_scores
    final_scores = apply_filters_to_scores(final_scores, min_year, min_rating)

    valid_indices = np.where(final_scores > 0)[0]
    if len(valid_indices) == 0:
        return [], {}, {}

    top_indices = valid_indices[np.argsort(final_scores[valid_indices])[::-1]][:TOP_RECOMMENDATIONS].tolist()
    score_dict = {i: float(final_scores[i]) for i in top_indices}
    reason_dict = {
        i: f"키워드 {kw_scores[i]*100:.1f}% · 문맥 의미 {sem_scores[i]*100:.1f}%"
        for i in top_indices
    }
    return top_indices, score_dict, reason_dict


@st.cache_data(max_entries=200, show_spinner=False)
def recommend_blend_cached(indices_tuple, ratings_tuple, min_year, min_rating):
    selected_indices = list(indices_tuple)
    weights = np.array(ratings_tuple, dtype=np.float32)
    weights = weights / np.sum(weights)

    user_sem = np.sum([w * semantic_embeddings[i].astype(np.float32) for i, w in zip(selected_indices, weights)], axis=0)
    norm = np.linalg.norm(user_sem)
    if norm > 0:
        user_sem = user_sem / norm
    sem_scores = np.dot(semantic_embeddings, user_sem)

    user_kw = np.asarray(sum(w * keyword_matrix[i] for i, w in zip(selected_indices, weights)).todense()).ravel()
    kw_norm = np.linalg.norm(user_kw)
    if kw_norm > 0:
        user_kw = user_kw / kw_norm
    kw_scores = keyword_matrix.dot(user_kw)

    user_g = np.sum([w * genre_matrix[i] for i, w in zip(selected_indices, weights)], axis=0)
    g_norm = np.linalg.norm(user_g)
    if g_norm > 0:
        user_g = user_g / g_norm
    g_scores = genre_matrix @ user_g

    final_scores = KEYWORD_WEIGHT * kw_scores + SEMANTIC_WEIGHT * sem_scores + GENRE_BONUS * g_scores
    for i in selected_indices:
        final_scores[i] = -1.0
    final_scores = apply_filters_to_scores(final_scores, min_year, min_rating)

    valid_indices = np.where(final_scores > 0)[0]
    if len(valid_indices) == 0:
        return [], {}, {}

    top_indices = valid_indices[np.argsort(final_scores[valid_indices])[::-1]][:TOP_RECOMMENDATIONS].tolist()
    score_dict = {i: float(final_scores[i]) for i in top_indices}
    reason_dict = {
        i: f"취향 벡터 일치도 {sem_scores[i]*100:.1f}% · 키워드 {kw_scores[i]*100:.1f}%"
        for i in top_indices
    }
    return top_indices, score_dict, reason_dict


@st.cache_data(max_entries=200, show_spinner=False)
def recommend_sentence_cached(query_text, min_year, min_rating):
    q_emb = get_embedding_model().encode([query_text], convert_to_numpy=True, normalize_embeddings=True)[0].astype(np.float32)
    sem_scores = np.dot(semantic_embeddings, q_emb)
    q_kw_vec = keyword_vectorizer.transform([query_text])
    kw_scores = keyword_matrix.dot(q_kw_vec.T).toarray().ravel()

    final_scores = 0.85 * sem_scores + 0.15 * kw_scores
    final_scores = apply_filters_to_scores(final_scores, min_year, min_rating)

    valid_indices = np.where(final_scores > 0)[0]
    if len(valid_indices) == 0:
        return [], {}, {}

    top_indices = valid_indices[np.argsort(final_scores[valid_indices])[::-1]][:TOP_RECOMMENDATIONS].tolist()
    score_dict = {i: float(final_scores[i]) for i in top_indices}
    reason_dict = {i: f"문맥 의미 일치도: {sem_scores[i]*100:.2f}%" for i in top_indices}
    return top_indices, score_dict, reason_dict


def render_movie_cards(movie_indices, scores=None, reasons=None, columns=5):
    if scores is None:
        scores = {}
    if reasons is None:
        reasons = {}

    cards = []
    for index in movie_indices:
        row = movies.iloc[index]
        info = get_movie_info(int(index))

        title = html.escape(str(row["title"]))
        year = html.escape(str(info["year"]))
        rating = info["rating"]
        overview = html.escape(str(info["overview"]))
        poster_url = info["poster_url"]
        ott_text = html.escape(str(info.get("ott", "정보 없음")))

        if not poster_url:
            poster_html = '<div class="poster-empty">포스터 없음</div>'
        else:
            safe_url = html.escape(poster_url, quote=True)
            poster_html = f'<img class="movie-poster" src="{safe_url}" loading="lazy">'

        score_html = f'<div class="movie-score">추천 점수: {scores[index] * 100:.2f}%</div>' if index in scores else ""
        reason_html = f'<div class="movie-reason">{html.escape(reasons[index])}</div>' if index in reasons else ""
        rating_text = f"⭐ {rating:.1f} / 10" if rating > 0 else "평점 정보 없음"

        card_item = (
            f'<div class="movie-card">'
            f'<div class="poster-container">{poster_html}</div>'
            f'<div class="movie-content">'
            f'<div class="movie-title">{title}</div>'
            f'<div class="movie-meta">📅 {year}</div>'
            f'<div class="movie-rating">{rating_text}</div>'
            f'<div class="movie-ott">📺 KR OTT: {ott_text}</div>'
            f'{score_html}'
            f'<div class="movie-overview">{overview if overview else "줄거리 정보 없음"}</div>'
            f'{reason_html}'
            f'</div></div>'
        )
        cards.append(card_item)

    card_html = (
        f'<style>'
        f'.movie-grid {{ display: grid; grid-template-columns: repeat({columns}, minmax(0, 1fr)); gap: 16px; width: 100%; margin: 12px 0; }}'
        f'.movie-card {{ background: #20242b; color: white; border-radius: 12px; overflow: hidden; box-shadow: 0 3px 12px rgba(0,0,0,0.2); border: 1px solid #3b414b; }}'
        f'.poster-container {{ width: 100%; aspect-ratio: 2 / 3; background: #343a40; }}'
        f'.movie-poster {{ width: 100%; height: 100%; object-fit: cover; display: block; }}'
        f'.poster-empty {{ width: 100%; height: 100%; min-height: 180px; display: flex; align-items: center; justify-content: center; color: #bbbbbb; }}'
        f'.movie-content {{ padding: 12px; }}'
        f'.movie-title {{ font-size: 15px; font-weight: bold; margin-bottom: 6px; line-height: 1.4; }}'
        f'.movie-meta {{ color: #d1d5db; font-size: 12px; margin-bottom: 4px; }}'
        f'.movie-rating {{ color: #ffd166; font-size: 13px; margin-bottom: 6px; }}'
        f'.movie-ott {{ background: #2d333f; color: #7dd3fc; font-size: 11px; padding: 4px 7px; border-radius: 6px; margin-bottom: 8px; }}'
        f'.movie-score {{ color: #8fd3ff; font-weight: bold; font-size: 12px; margin-bottom: 8px; }}'
        f'.movie-overview {{ font-size: 12px; line-height: 1.5; color: #dddddd; display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical; overflow: hidden; }}'
        f'.movie-reason {{ font-size: 11px; color: #a7e8b0; margin-top: 8px; line-height: 1.4; }}'
        f'@media(max-width: 900px) {{ .movie-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}'
        f'</style>'
        f'<div class="movie-grid">{"".join(cards)}</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


@st.cache_data(max_entries=300, show_spinner=False)
def search_movie_candidates(title):
    title = title.strip()
    if not title:
        return None, []
    exact = movies[movies["title"].str.lower() == title.lower()]
    if len(exact) > 0:
        return int(exact.index[0]), []

    matches = process.extract(title, title_list, scorer=fuzz.WRatio, limit=5)
    matches = [m for m in matches if m[1] >= FUZZY_THRESHOLD]
    if not matches:
        return None, []
    return int(matches[0][2]), matches


# ============================================================
# 5. 웹 UI 구성 (6대 핵심 기능 탭)
# ============================================================

st.title("🎬 AI 기반 맞춤형 영화 추천 시스템")
st.caption(f"TMDB 100만 편 정제 · 상위 {len(movies):,}편 하이브리드(TF-IDF + 384차원 의미 임베딩) 추천 엔진")

with st.expander("⚙️ 추천 결과 필터 설정 (개봉 연도 & 최소 평점)"):
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        min_year = st.number_input("최소 개봉 연도 (1900 입력 시 제한 없음)", min_value=1900, max_value=2026, value=1900, step=1)
    with col_f2:
        min_rating = st.slider("최소 TMDB 평점 (0.0 입력 시 제한 없음)", min_value=0.0, max_value=9.5, value=0.0, step=0.5)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. 유사 영화 추천",
    "2. 키워드 검색",
    "3. 취향 벡터 합성",
    "4. 분위기 문장 검색",
    "5. 키워드 분석",
    "6. 상세정보 & OTT"
])

# --- TAB 1: 유사 영화 추천 ---
with tab1:
    st.warning("⚠️ 반드시 정확한 영화 제목을 영어로 입력해 주세요! 철자나 띄어쓰기가 다르면 검색되지 않을 수 있습니다.")
    t1 = st.text_input("좋아하는 영화 제목을 입력하세요", placeholder="예: Spider-Man: Brand New Day, The Shawshank Redemption", key="t1")
    if st.button("유사 영화 추천받기", key="b1", type="primary"):
        if t1:
            idx, matches = search_movie_candidates(t1)
            if idx is None:
                st.warning(f"'{t1}' 영화를 찾을 수 없습니다. 철자를 확인해 주세요.")
            else:
                if matches and movies.iloc[idx]["title"].lower() != t1.strip().lower():
                    st.info(f"입력한 '{t1}'와 가장 유사한 **'{movies.iloc[idx]['title']}'** 기준으로 추천합니다.")
                top_indices, score_dict, reason_dict = recommend_similar_cached(idx, int(min_year), float(min_rating))
                if not top_indices:
                    st.warning("설정하신 연도/평점 필터 조건을 만족하는 추천 영화가 없습니다.")
                else:
                    render_movie_cards(top_indices, scores=score_dict, reasons=reason_dict)

# --- TAB 2: 키워드 검색 추천 ---
with tab2:
    RELATED_TERMS = {
        "sci-fi": ["science fiction"], "sci fi": ["science fiction"], "sf": ["science fiction"],
        "alien": ["extraterrestrial"], "space": ["outer space"], "robot": ["android", "cyborg"],
        "monster": ["creature"], "superhero": ["super hero"],
        "우주": ["space", "outer space"], "외계인": ["alien", "extraterrestrial"],
        "액션": ["action"], "공포": ["horror"], "모험": ["adventure"],
        "판타지": ["fantasy"], "범죄": ["crime"]
    }
    st.warning("⚠️ 반드시 정확한 영화 키워드를 영어로 입력해 주세요! 철자나 띄어쓰기가 다르면 검색되지 않을 수 있습니다.")
    t2 = st.text_input("검색어를 쉼표(,)로 구분해 입력하세요", placeholder="예: 우주, time travel, SF", key="t2")
    if st.button("키워드로 검색하기", key="b2", type="primary"):
        if t2:
            terms = [term.strip().lower() for term in t2.split(",") if term.strip()]
            expanded = []
            for term in terms:
                expanded.append(term)
                if term in RELATED_TERMS:
                    expanded.extend(RELATED_TERMS[term])
            expanded = tuple(dict.fromkeys(expanded))

            top_indices, score_dict, reason_dict = recommend_keyword_cached(expanded, int(min_year), float(min_rating))
            if not top_indices:
                st.warning("조건에 맞는 추천 영화를 찾지 못했습니다.")
            else:
                render_movie_cards(top_indices, scores=score_dict, reasons=reason_dict)

# --- TAB 3: 취향 벡터 합성 추천 ---
with tab3:
    st.warning("⚠️ 반드시 정확한 영화 제목을 영어로 입력해 주세요! 철자나 띄어쓰기가 다르면 검색되지 않을 수 있습니다.")
    st.markdown("좋아하는 인생 영화 여러 편과 각각의 별점을 입력하면 **가중 L2 정규화 취향 벡터**를 합성해 추천합니다.")
    c1, c2 = st.columns([3, 1])
    with c1:
        m1 = st.text_input("영화 1", placeholder="예: Harry Potter and the Chamber of Secrets", key="m1")
        m2 = st.text_input("영화 2", placeholder="예: Interstellar", key="m2")
        m3 = st.text_input("영화 3 (선택)", placeholder="예: Inception", key="m3")
    with c2:
        r1 = st.slider("영화 1 별점", 1.0, 5.0, 5.0, 0.5, key="r1")
        r2 = st.slider("영화 2 별점", 1.0, 5.0, 4.5, 0.5, key="r2")
        r3 = st.slider("영화 3 별점", 1.0, 5.0, 4.0, 0.5, key="r3")

    if st.button("내 취향 벡터 합성 추천", key="b3", type="primary"):
        inputs = [(m1, r1), (m2, r2), (m3, r3)]
        selected_indices, ratings = [], []
        for title_in, rate_in in inputs:
            if title_in.strip():
                idx, _ = search_movie_candidates(title_in)
                if idx is not None and idx not in selected_indices:
                    selected_indices.append(idx)
                    ratings.append(float(rate_in))

        if not selected_indices:
            st.warning("유효한 영화 제목을 1편 이상 입력해 주세요.")
        else:
            st.success("반영된 영화: " + ", ".join([f"{movies.iloc[i]['title']}({r}점)" for i, r in zip(selected_indices, ratings)]))
            top_indices, score_dict, reason_dict = recommend_blend_cached(
                tuple(selected_indices), tuple(ratings), int(min_year), float(min_rating)
            )
            if not top_indices:
                st.warning("조건에 맞는 추천 영화가 없습니다.")
            else:
                render_movie_cards(top_indices, scores=score_dict, reasons=reason_dict)

# --- TAB 4: 분위기/줄거리 자연어 검색 ---
with tab4:
    st.warning("⚠️ 반드시 정확한 분위기/줄거리를 영어로 입력해 주세요! 철자나 띄어쓰기가 다르면 검색되지 않을 수 있습니다.")
    t4 = st.text_input(
        "원하는 영화의 줄거리나 분위기를 문장으로 입력하세요",
        placeholder="예: A lonely astronaut surviving on Mars using science and hope",
        key="t4"
    )
    if st.button("문맥 의미로 영화 찾기", key="b4", type="primary"):
        if t4.strip():
            top_indices, score_dict, reason_dict = recommend_sentence_cached(t4.strip(), int(min_year), float(min_rating))
            if not top_indices:
                st.warning("조건에 맞는 영화를 찾지 못했습니다.")
            else:
                render_movie_cards(top_indices, scores=score_dict, reasons=reason_dict)

# --- TAB 5: 영화 키워드 추출 & TF-IDF 분석 ---
with tab5:
    st.warning("⚠️ 반드시 정확한 영화 제목을 영어로 입력해 주세요! 철자나 띄어쓰기가 다르면 검색되지 않을 수 있습니다.")
    t5 = st.text_input("키워드를 추출할 영화 제목을 입력하세요", placeholder="예: about time", key="t5")
    if st.button("TF-IDF 키워드 분석", key="b5", type="primary"):
        if t5.strip():
            idx, _ = search_movie_candidates(t5)
            if idx is None:
                st.warning("영화를 찾을 수 없습니다.")
            else:
                row = movies.iloc[idx]
                st.subheader(f"📊 '{row['title']}' 핵심 키워드 분석")
                col_a, col_b = st.columns([1, 2])
                with col_a:
                    render_movie_cards([idx], columns=1)
                with col_b:
                    st.markdown(f"**장르:** {', '.join(row['genres_list']) if row['genres_list'] else '정보 없음'}")
                    st.markdown(f"**TMDB 주요 키워드:** {', '.join(row['keywords_list']) if row['keywords_list'] else '없음'}")
                    st.markdown("**줄거리 핵심 키워드 (TF-IDF 가중치 순위):**")
                    scores = overview_matrix[idx].toarray().flatten()
                    kw_rows = []
                    for rank, kw in enumerate(row["overview_keywords"], 1):
                        kw_idx = np.where(overview_features == kw)[0]
                        sc = float(scores[kw_idx[0]]) if len(kw_idx) > 0 else 0.0
                        kw_rows.append({"순위": rank, "핵심 키워드": kw, "TF-IDF 중요도": round(sc, 4)})
                    st.dataframe(pd.DataFrame(kw_rows), use_container_width=True, hide_index=True)

# --- TAB 6: 영화 상세 정보 & 한국(KR) OTT 조회 ---
with tab6:
    st.warning("⚠️ 반드시 정확한 영화 제목을 영어로 입력해 주세요! 철자나 띄어쓰기가 다르면 검색되지 않을 수 있습니다.")
    t6 = st.text_input("상세 정보 및 한국 OTT를 확인할 영화 제목", placeholder="예: Parasite", key="t6")
    if st.button("상세 정보 조회", key="b6", type="primary"):
        if t6.strip():
            idx, _ = search_movie_candidates(t6)
            if idx is None:
                st.warning("영화를 찾을 수 없습니다.")
            else:
                row = movies.iloc[idx]
                info = get_movie_info(idx)
                col_a, col_b = st.columns([1, 2])
                with col_a:
                    render_movie_cards([idx], columns=1)
                with col_b:
                    st.subheader(row["title"])
                    st.markdown(f"- **개봉 연도:** {info['year']}")
                    st.markdown(f"- **TMDB 평점:** {info['rating']:.1f} / 10" if info["rating"] > 0 else "- **TMDB 평점:** 정보 없음")
                    st.markdown(f"- **한국(KR) 스트리밍 OTT:** `{info['ott']}`")
                    st.markdown(f"- **장르:** {', '.join(row['genres_list']) if row['genres_list'] else '정보 없음'}")
                    st.markdown("**줄거리:**")
                    st.write(info["overview"])

st.divider()
st.caption("영화 데이터, 포스터 및 OTT 정보 출처: TMDB | This product uses the TMDB API but is not endorsed or certified by TMDB.")
