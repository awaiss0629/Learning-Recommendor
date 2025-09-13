import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import NMF
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Learning Path Recommender", page_icon="🎓", layout="wide")

REQUIRED_COLS = ["intern_id","course_id","rating","completed","title","category","difficulty","duration"]
DEFAULT_FILE = "intern_learning_combined.csv"

@st.cache_data(show_spinner=False)
def read_csv(src):
    df = pd.read_csv(src)
    if "duration" in df.columns:
        d = df["duration"].astype(str).str.lower().str.replace("h","",regex=False).str.extract(r"(\d+)")
        df["duration_hours"] = pd.to_numeric(d[0], errors="coerce")
    else:
        df["duration_hours"] = np.nan
    return df

def build_uim(df):
    x = df.copy()
    if "score" not in x.columns:
        x["score"] = x["rating"].fillna(0) + 1.5 * x["completed"].fillna(0)
    uim = x.pivot_table(index="intern_id", columns="course_id", values="score", aggfunc="mean").fillna(0.0)
    return uim

def nmf_predict(uim, k):
    n_users, n_items = uim.shape
    if min(n_users, n_items) < 2:
        return None
    k = int(max(2, min(k, min(n_users, n_items))))
    model = NMF(n_components=k, init="nndsvda", max_iter=400, random_state=42, solver="cd")
    W = model.fit_transform(uim.values)
    H = model.components_
    preds = MinMaxScaler().fit_transform(W @ H)
    return pd.DataFrame(preds, index=uim.index, columns=uim.columns)

def popularity(df):
    d = df.copy()
    d["pop_score"] = d["completed"].fillna(0)*2.0 + d["rating"].fillna(0)
    return (
        d.groupby("course_id")
        .agg(pop_score=("pop_score","mean"),
             title=("title","first"),
             category=("category","first"),
             difficulty=("difficulty","first"),
             duration=("duration","first"),
             duration_hours=("duration_hours","first"))
        .reset_index()
        .sort_values("pop_score", ascending=False)
    )

def recommend_for(intern_id, df, preds_df, top_k, diversify=True):
    if preds_df is None or intern_id not in preds_df.index:
        return pd.DataFrame()
    seen = set(df.loc[df["intern_id"]==intern_id, "course_id"].unique())
    scores = preds_df.loc[intern_id].drop(labels=list(seen), errors="ignore").sort_values(ascending=False)
    if scores.empty:
        return pd.DataFrame()
    meta = df.drop_duplicates("course_id").set_index("course_id")[["title","category","difficulty","duration","duration_hours"]]
    recs = pd.DataFrame({"pred_score": scores}).join(meta, how="left").reset_index().rename(columns={"index":"course_id"})
    if diversify:
        out, used = [], set()
        for _, r in recs.iterrows():
            c = r.get("category")
            if (c not in used) or (len(out) < top_k//2):
                out.append(r); used.add(c)
            if len(out) >= top_k: break
        if len(out) < top_k:
            out.extend(recs.iloc[len(out):top_k].to_dict("records"))
        recs = pd.DataFrame(out)
    return recs.head(top_k)

def course_card(row, i):
    with st.container(border=True):
        c = st.columns([0.12,0.68,0.2])
        c[0].markdown(f"### {i}")
        c[1].markdown(f"**{row.get('title','') }**  \n*Category:* {row.get('category','—')} • *Difficulty:* {row.get('difficulty','—')} • *Duration:* {row.get('duration','—')}")
        s = row.get("pred_score", row.get("pop_score", None))
        if isinstance(s,(int,float)): c[2].metric("Match", f"{s:.2f}")

st.title("🎓 Learning Path Recommendation System")

with st.sidebar:
    st.header("Data")
    file_src = st.text_input("CSV filename or path", value=DEFAULT_FILE)
    up = st.file_uploader("…or upload CSV", type=["csv"])
    load_btn = st.button("Load data", use_container_width=True)

status = st.empty()
df = None
err = None

try:
    if up is not None:
        df = read_csv(up)
        status.info("Loaded from upload.")
    elif (load_btn or True) and os.path.exists(file_src):
        df = read_csv(file_src)
        status.info(f"Loaded from path: {file_src}")
    else:
        status.warning(f"Waiting for CSV. Put **{DEFAULT_FILE}** in the working directory or upload a file.")
except Exception as e:
    err = str(e)

if err:
    st.error(f"Read error: {err}")

if df is None:
    st.stop()

missing = [c for c in REQUIRED_COLS if c not in df.columns]
if missing:
    st.warning(f"Columns missing: {missing}. The app expects {REQUIRED_COLS}.")

st.success(f"Rows: {len(df):,} • Interns: {df['intern_id'].nunique()} • Courses: {df['course_id'].nunique()}")

uim = build_uim(df)
n_users, n_items = uim.shape
safe_k_max = int(max(2, min(n_users, n_items))) if min(n_users, n_items) >= 2 else 2
max_courses = int(df["course_id"].nunique())

with st.sidebar:
    st.header("Model")
    k = st.slider("Latent factors (k)", 2, safe_k_max, min(4, safe_k_max))
    n_recs = st.slider("Recommendations", 1, max_courses, min(5, max_courses))
    diversify = st.checkbox("Diversify by category", True)

tab1, tab2, tab3 = st.tabs(["Recommend", "Cold Start", "Data Preview"])

with tab3:
    st.write("Preview shows first 200 rows.")
    st.dataframe(df.head(200), use_container_width=True, height=420)

with tab1:
    ids = sorted(df["intern_id"].unique().tolist())
    if not ids:
        st.info("No intern_id values found.")
    else:
        intern = st.selectbox("intern_id", ids)
        preds = nmf_predict(uim, k)
        if preds is None:
            base = popularity(df)
            taken = set(df.loc[df["intern_id"]==intern, "course_id"].unique())
            base = base[~base["course_id"].isin(taken)].head(n_recs)
            st.caption("Insufficient data for NMF; showing popularity-based suggestions.")
            if base.empty:
                st.info("No new courses to suggest.")
            else:
                for i, (_, r) in enumerate(base.iterrows(), start=1): course_card(r,i)
        else:
            recs = recommend_for(intern, df, preds, n_recs, diversify)
            if recs.empty:
                st.info("No new courses to suggest.")
            else:
                for i, (_, r) in enumerate(recs.iterrows(), start=1): course_card(r,i)

with tab2:
    cats = sorted(df["category"].dropna().unique().tolist())
    diffs = sorted(df["difficulty"].dropna().unique().tolist())
    c1,c2,c3 = st.columns([1,1,1])
    pick_cats = c1.multiselect("Preferred categories", cats)
    pick_diffs = c2.multiselect("Preferred difficulty", diffs)
    cold_k = c3.slider("Results", 1, max_courses, min(8, max_courses), key="coldk")
    tbl = popularity(df)
    if pick_cats: tbl = tbl[tbl["category"].isin(pick_cats)]
    if pick_diffs: tbl = tbl[tbl["difficulty"].isin(pick_diffs)]
    st.subheader("Suggested Starter Path")
    if tbl.empty:
        st.info("No courses match filters.")
    else:
        for i, (_, r) in enumerate(tbl.head(cold_k).iterrows(), start=1): course_card(r,i)
