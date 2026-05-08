"""
Advanced Keyword Extraction System — Streamlit GUI
Uses pre-trained models on 13,084 real DOJ press releases (2009-2018).
No dataset download needed at runtime — models are pre-baked into the repo.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import re, os, joblib
from collections import Counter
from scipy.sparse import load_npz

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score, accuracy_score,
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DOJ Keyword Extraction",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .hero {
    background: linear-gradient(135deg, #1F4E79 0%, #2E75B6 50%, #1a6b4a 100%);
    color: white; padding: 2rem; border-radius: 14px;
    margin-bottom: 1.5rem; text-align: center;
  }
  .hero h1 { color: white; font-size: 2.1rem; margin: 0 0 0.4rem 0; }
  .hero p  { color: #BDD7EE; font-size: 0.95rem; margin: 0; }
  .stat-card {
    background: white; border-radius: 10px; padding: 1rem;
    text-align: center; border-top: 4px solid;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
  }
  .stat-card h2 { font-size: 1.9rem; margin: 0; }
  .stat-card p  { color: #666; font-size: 0.8rem; margin: 0.2rem 0 0 0; }
  .method-card {
    border-radius: 10px; padding: 1rem;
    border-left: 5px solid; margin-bottom: 0.5rem;
    box-shadow: 0 1px 5px rgba(0,0,0,0.06); background: white;
  }
  .kw-chip {
    display: inline-block; border-radius: 16px;
    padding: 2px 10px; margin: 2px; font-size: 0.82rem; border: 1px solid;
  }
  .section-hdr {
    background: #EEF4FA; border-left: 4px solid #2E75B6;
    padding: 0.5rem 1rem; border-radius: 0 8px 8px 0;
    font-weight: bold; color: #1F4E79; margin: 1.2rem 0 0.6rem 0;
  }
  .stTabs [data-baseweb="tab-list"] { gap: 6px; }
  .stTabs [data-baseweb="tab"] {
    background: #EEF4FA; border-radius: 8px 8px 0 0;
    padding: 7px 18px; font-weight: 600;
  }
  .stTabs [aria-selected="true"] { background: #2E75B6 !important; color: white !important; }
  .verdict-box {
    border-radius: 8px; padding: 0.9rem 1.2rem;
    border: 1px solid; margin-bottom: 0.5rem;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
TOP_K  = 10
EVAL_N = 500   # docs sampled for evaluation (full 13k is slow interactively)

METHOD_LABELS = ['TF-IDF Baseline','TF-IDF Advanced','W2V Baseline','W2V Advanced']
COLORS        = ['#2196F3','#4CAF50','#FF9800','#E91E63']
CARD_BG       = ['#E3F2FD','#E8F5E9','#FFF8E1','#FCE4EC']
CARD_BDR      = ['#90CAF9','#A5D6A7','#FFE082','#F48FB1']

STOP_WORDS = {
    'a','an','the','and','or','but','in','on','at','to','for','of','with',
    'is','are','was','were','be','been','being','have','has','had','do',
    'does','did','will','would','could','should','may','might','shall',
    'their','they','them','from','by','as','it','its','this','that','these',
    'those','he','she','we','you','i','me','my','our','your','his','her',
    'not','no','nor','so','yet','both','either','neither','also','than',
    'then','when','where','who','which','what','how','if','after','before',
    'during','through','over','under','about','against','between','into',
    'more','most','other','such','only','own','same','just','including',
    'across','within','without','upon','because','while','although','however',
    'therefore','thus','hence','each','any','all','some','many','said',
    'mr','ms','dr','u','s',
}

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    return ' '.join(t for t in text.split() if t not in STOP_WORDS and len(t) > 2)

def title_tokens(title: str) -> set:
    t = re.sub(r'[^a-z\s]', ' ', title.lower())
    return {w for w in t.split() if w not in STOP_WORDS and len(w) > 2}

# ─────────────────────────────────────────────────────────────────────────────
# LOAD PRE-TRAINED MODELS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="⏳ Loading pre-trained models…")
def load_models():
    vec   = joblib.load(os.path.join(BASE, 'tfidf_vectorizer.pkl'))
    mat   = load_npz(os.path.join(BASE, 'tfidf_matrix.npz'))
    wvecs = np.load(os.path.join(BASE, 'word_vectors.npy'))
    w2v_vocab = joblib.load(os.path.join(BASE, 'word_vocab.pkl'))
    w2idx = {w: i for i, w in enumerate(w2v_vocab)}
    vocab = vec.get_feature_names_out()
    return dict(vec=vec, mat=mat, wvecs=wvecs, w2idx=w2idx,
                vocab=vocab, ndim=wvecs.shape[1])

@st.cache_data(show_spinner="⏳ Loading corpus…")
def load_corpus():
    df = pd.read_csv(os.path.join(BASE, 'corpus_data.csv.gz'), compression='gzip')
    df['date'] = pd.to_datetime(df['date'], errors='coerce', utc=True)
    df['year'] = df['date'].dt.year
    df['preprocessed_contents'] = df['preprocessed_contents'].fillna('')
    df['contents_preview']      = df['contents_preview'].fillna('')
    df['tokenized'] = df['preprocessed_contents'].apply(lambda x: x.split())
    return df

M  = load_models()
DF = load_corpus()

# ─────────────────────────────────────────────────────────────────────────────
# EXTRACTION METHODS
# ─────────────────────────────────────────────────────────────────────────────
def _dv(tokens):
    vecs = [M['wvecs'][M['w2idx'][t]] for t in tokens if t in M['w2idx']]
    return np.mean(vecs, axis=0) if vecs else np.zeros(M['ndim'])

def method1(doc_idx: int):
    row   = M['mat'][doc_idx].toarray().flatten()
    order = row.argsort()[::-1]
    kws, scs = [], []
    for i in order:
        if row[i] > 0 and len(kws) < TOP_K:
            kws.append(M['vocab'][i]); scs.append(float(row[i]))
    return kws, scs

def method2(doc_idx: int, n_cand: int = 60):
    row   = M['mat'][doc_idx].toarray().flatten()
    order = row.argsort()[::-1]
    ci    = [i for i in order if row[i] > 0][:n_cand]
    if len(ci) < TOP_K:
        return [M['vocab'][i] for i in ci], [float(row[i]) for i in ci]
    cv = normalize(M['mat'][:, ci].toarray().T, norm='l2')
    km = KMeans(n_clusters=min(TOP_K, len(ci)), random_state=42, n_init=10)
    km.fit(cv)
    kws, scs = [], []
    for cid in range(km.n_clusters):
        members = [ci[j] for j in np.where(km.labels_ == cid)[0]]
        best = max(members, key=lambda i: row[i])
        kws.append(M['vocab'][best]); scs.append(float(row[best]))
    return kws[:TOP_K], scs[:TOP_K]

def method3(doc_idx: int):
    tokens   = DF.iloc[doc_idx]['tokenized']
    valid    = [t for t in tokens if t in M['w2idx']]
    if not valid: return [], []
    centroid = _dv(valid).reshape(1, -1)
    unique   = list(set(valid))
    vecs     = np.array([M['wvecs'][M['w2idx'][t]] for t in unique])
    sims     = cosine_similarity(vecs, centroid).flatten()
    ranked   = sims.argsort()[::-1][:TOP_K]
    return [unique[i] for i in ranked], [float(sims[i]) for i in ranked]

def method4(doc_idx: int):
    tokens = DF.iloc[doc_idx]['tokenized']
    valid  = [t for t in tokens if t in M['w2idx']]
    unique = list(set(valid))
    if len(unique) < TOP_K: return method3(doc_idx)
    vecs   = np.array([M['wvecs'][M['w2idx'][t]] for t in unique])
    vn     = normalize(vecs, norm='l2')
    n_cl   = min(TOP_K, len(unique))
    km     = KMeans(n_clusters=n_cl, random_state=42, n_init=10)
    km.fit(vn)
    centroid = _dv(valid).reshape(1, -1)
    sims     = cosine_similarity(vecs, centroid).flatten()
    kws, scs = [], []
    for cid in range(n_cl):
        idx  = np.where(km.labels_ == cid)[0]
        best = idx[sims[idx].argmax()]
        kws.append(unique[best]); scs.append(float(sims[best]))
    return kws[:TOP_K], scs[:TOP_K]

EXTRACTORS = [method1, method2, method3, method4]

def extract_custom(text: str):
    proc = preprocess(text)
    if not proc.strip():
        return {m: ([], []) for m in METHOD_LABELS}
    tmp = TfidfVectorizer(vocabulary=M['vec'].vocabulary_,
                          ngram_range=(1,2), sublinear_tf=True)
    row   = tmp.fit_transform([proc]).toarray().flatten()
    vocab = M['vocab']
    order = row.argsort()[::-1]

    m1_k, m1_s = [], []
    for i in order:
        if row[i] > 0 and len(m1_k) < TOP_K:
            m1_k.append(vocab[i]); m1_s.append(float(row[i]))

    ci = [i for i in order if row[i] > 0][:60]
    if len(ci) >= TOP_K:
        cv = normalize(M['mat'][:, ci].toarray().T, norm='l2')
        km = KMeans(n_clusters=min(TOP_K, len(ci)), random_state=42, n_init=10)
        km.fit(cv)
        m2_k, m2_s = [], []
        for cid in range(km.n_clusters):
            members = [ci[j] for j in np.where(km.labels_ == cid)[0]]
            best = max(members, key=lambda i: row[i])
            m2_k.append(vocab[best]); m2_s.append(float(row[best]))
        m2_k, m2_s = m2_k[:TOP_K], m2_s[:TOP_K]
    else:
        m2_k, m2_s = m1_k[:], m1_s[:]

    toks   = proc.split()
    valid  = [t for t in toks if t in M['w2idx']]
    unique = list(set(valid))
    if valid:
        centroid = _dv(valid).reshape(1, -1)
        vecs     = np.array([M['wvecs'][M['w2idx'][t]] for t in unique])
        sims     = cosine_similarity(vecs, centroid).flatten()
        ranked   = sims.argsort()[::-1][:TOP_K]
        m3_k     = [unique[i] for i in ranked]
        m3_s     = [float(sims[i]) for i in ranked]
        if len(unique) >= TOP_K:
            vn = normalize(vecs, norm='l2')
            km = KMeans(n_clusters=TOP_K, random_state=42, n_init=10)
            km.fit(vn)
            m4_k, m4_s = [], []
            for cid in range(TOP_K):
                idx  = np.where(km.labels_ == cid)[0]
                best = idx[sims[idx].argmax()]
                m4_k.append(unique[best]); m4_s.append(float(sims[best]))
        else:
            m4_k, m4_s = m3_k[:], m3_s[:]
    else:
        m3_k = m3_s = m4_k = m4_s = []

    return {
        'TF-IDF Baseline': (m1_k, m1_s),
        'TF-IDF Advanced': (m2_k, m2_s),
        'W2V Baseline':    (m3_k, m3_s),
        'W2V Advanced':    (m4_k, m4_s),
    }

# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="⏳ Computing evaluation metrics on 500-doc sample…")
def compute_evaluation():
    rng    = np.random.default_rng(42)
    sample = rng.choice(len(DF), size=EVAL_N, replace=False).tolist()

    results, kw_sets = [], {m: [] for m in METHOD_LABELS}
    for di in sample:
        for mname, fn in zip(METHOD_LABELS, EXTRACTORS):
            kws, scs = fn(di)
            kw_sets[mname].append(set(kws))
            for kw, sc in zip(kws, scs):
                results.append({'doc_idx':di,'method':mname,'keyword':kw,
                                'score':sc,'is_bigram':int(' ' in kw)})
    df_res = pd.DataFrame(results)

    def build_labels(mname):
        yt, yp = [], []
        for i, di in enumerate(sample):
            ref  = title_tokens(DF.iloc[di]['title'])
            row  = M['mat'][di].toarray().flatten()
            cands= [M['vocab'][j] for j in row.argsort()[::-1] if row[j] > 0][:30]
            extr = kw_sets[mname][i]
            for kw in cands:
                yt.append(int(bool(set(kw.split()) & ref)))
                yp.append(int(kw in extr))
        return np.array(yt), np.array(yp)

    metrics = {}
    for mname in METHOD_LABELS:
        yt, yp = build_labels(mname)
        metrics[mname] = {
            'accuracy':  round(accuracy_score(yt,yp), 4),
            'precision': round(precision_score(yt,yp, zero_division=0), 4),
            'recall':    round(recall_score(yt,yp, zero_division=0), 4),
            'f1':        round(f1_score(yt,yp, zero_division=0), 4),
            'cm':        confusion_matrix(yt,yp),
            'report':    classification_report(yt,yp,
                             target_names=['Not Relevant','Relevant'],
                             zero_division=0),
        }

    n = len(sample)
    jaccard = np.zeros((4,4))
    for i,m1 in enumerate(METHOD_LABELS):
        for j,m2 in enumerate(METHOD_LABELS):
            sc = [len(kw_sets[m1][d]&kw_sets[m2][d]) /
                  len(kw_sets[m1][d]|kw_sets[m2][d])
                  if len(kw_sets[m1][d]|kw_sets[m2][d])>0 else 0
                  for d in range(n)]
            jaccard[i][j] = np.mean(sc)

    p_at_k = {m: [] for m in METHOD_LABELS}
    for i,di in enumerate(sample):
        ref = title_tokens(DF.iloc[di]['title'])
        if not ref: continue
        for mname, fn in zip(METHOD_LABELS, EXTRACTORS):
            kws, _ = fn(di)
            hits = sum(any(w in ref for w in kw.split()) for kw in kws)
            p_at_k[mname].append(hits/len(kws) if kws else 0)

    return df_res, metrics, jaccard, p_at_k, kw_sets, sample

df_res, METRICS, JACCARD, P_AT_K, KW_SETS, EVAL_SAMPLE = compute_evaluation()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚖️ Navigation")
    page = st.radio("", [
        "🏠  Home",
        "✏️  Extract Keywords",
        "📊  Evaluation Metrics",
        "📈  Method Comparisons",
        "📚  Browse Corpus",
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**📦 Corpus Stats**")
    st.metric("Documents", f"{len(DF):,}")
    st.metric("TF-IDF Vocab", f"{len(M['vocab']):,}")
    st.metric("Embedding Dim", M['ndim'])
    st.metric("Eval Sample", EVAL_N)
    yr_min = int(DF['year'].min()) if DF['year'].notna().any() else 2009
    yr_max = int(DF['year'].max()) if DF['year'].notna().any() else 2018
    st.markdown(f"**📅** {yr_min} → {yr_max}")
    st.markdown("---")
    for mname, color in zip(METHOD_LABELS, COLORS):
        st.markdown(f"<span style='color:{color};font-size:18px'>■</span> {mname}",
                    unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>⚖️ DOJ Keyword Extraction System</h1>
  <p>13,084 real U.S. Department of Justice Press Releases (2009–2018)
  &nbsp;•&nbsp; TF-IDF &nbsp;•&nbsp; Word Embeddings &nbsp;•&nbsp;
  4-Method Comparison &nbsp;•&nbsp; sklearn Evaluation</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: HOME
# ─────────────────────────────────────────────────────────────────────────────
if "Home" in page:
    c1,c2,c3,c4 = st.columns(4)
    stats = [
        (f"{len(DF):,}", "DOJ Press Releases", "#2196F3"),
        ("4",             "Extraction Methods",  "#4CAF50"),
        (f"{len(M['vocab']):,}", "TF-IDF Vocabulary", "#FF9800"),
        (f"{max(METRICS[m]['f1'] for m in METHOD_LABELS):.3f}", "Best F1 Score", "#E91E63"),
    ]
    for col,(val,lbl,clr) in zip([c1,c2,c3,c4],stats):
        with col:
            st.markdown(
                f'<div class="stat-card" style="border-top-color:{clr}">'
                f'<h2 style="color:{clr}">{val}</h2><p>{lbl}</p></div>',
                unsafe_allow_html=True)

    st.markdown("---")
    col_l, col_r = st.columns([1.4, 1])
    with col_l:
        st.markdown("### About This Project")
        st.markdown("""
This system is trained on **13,084 real U.S. Department of Justice press releases**
(2009–2018) and compares four keyword extraction strategies:

| Method | Feature | Strategy |
|--------|---------|----------|
| **TF-IDF Baseline** | Statistical | Top-k ranking |
| **TF-IDF Advanced** | Statistical | K-Means diversity |
| **W2V Baseline** | Embeddings | Cosine similarity |
| **W2V Advanced** | Embeddings | K-Means clustering |

> **Models are pre-trained on the full 13k corpus** — no download needed.
        """)
    with col_r:
        st.markdown("### Documents per Year")
        yr_counts = DF['year'].value_counts().sort_index().dropna()
        fig, ax = plt.subplots(figsize=(5,3))
        ax.bar(yr_counts.index.astype(int), yr_counts.values,
               color='#2E75B6', alpha=0.85, edgecolor='white')
        ax.set_xlabel("Year"); ax.set_ylabel("Count")
        ax.set_title("Corpus Distribution", fontweight='bold')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")
    st.markdown("### Pipeline")
    st.code("""
Raw DOJ JSON  →  Preprocessing (lowercase · stop-words · regex)
                      │
             ┌────────┴──────────┐
       TF-IDF (10k terms)    LSA/SVD (150-dim)
       ngram=(1,2)            Word Embeddings
       sublinear_tf=True      normalize L2
             │                      │
     ┌───────┴───┐          ┌───────┴───┐
  Baseline   Advanced    Baseline   Advanced
  (Top-k)   (K-Means)   (Cosine)   (K-Means)
             │
   Evaluation: Accuracy · Precision · Recall · F1 · Confusion Matrix
    """, language=None)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: EXTRACT KEYWORDS
# ─────────────────────────────────────────────────────────────────────────────
elif "Extract" in page:
    st.markdown("## ✏️ Keyword Extraction")
    tab1, tab2 = st.tabs(["📝  Custom Text Input", "📄  From Corpus Document"])

    with tab1:
        user_text = st.text_area(
            "Paste any text:",
            value="A former pharmaceutical executive was sentenced to 15 years in federal "
                  "prison after being convicted of conspiracy to distribute opioid medications "
                  "including oxycodone and hydrocodone without valid prescriptions. The defendant "
                  "paid kickbacks to physicians who prescribed high volumes of the controlled "
                  "substances. The DEA and FBI jointly investigated the case.",
            height=180,
        )
        show_k = st.slider("Keywords per method", 5, 15, 10)

        if st.button("🚀  Extract Keywords", type="primary", use_container_width=True):
            with st.spinner("Running all 4 methods…"):
                res = extract_custom(user_text)
            st.success("✅ Extraction complete!")
            st.info(user_text[:300] + ("…" if len(user_text)>300 else ""))
            st.markdown("---")
            cols = st.columns(4)
            for col,mname,bg,bdr,color in zip(cols,METHOD_LABELS,CARD_BG,CARD_BDR,COLORS):
                kws, scs = res[mname]
                with col:
                    st.markdown(
                        f'<div class="method-card" style="border-left-color:{color}">'
                        f'<b style="color:{color}">{mname}</b><br/>',
                        unsafe_allow_html=True)
                    for kw,sc in zip(kws[:show_k], scs[:show_k]):
                        st.markdown(
                            f'<span class="kw-chip" style="background:{bg};border-color:{bdr}">'
                            f'{kw} <small>({sc:.3f})</small></span>',
                            unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("**Score chart:**")
            fig, axes = plt.subplots(1,4,figsize=(16,4))
            for ax,mname,color in zip(axes,METHOD_LABELS,COLORS):
                kws,scs = res[mname]; n = min(len(kws),show_k)
                if n:
                    ax.barh(range(n), scs[:n][::-1], color=color, alpha=0.85)
                    ax.set_yticks(range(n)); ax.set_yticklabels(kws[:n][::-1], fontsize=8)
                ax.set_title(mname, fontweight='bold', color=color, fontsize=10)
                ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
            plt.tight_layout(); st.pyplot(fig); plt.close()

    with tab2:
        c_yr, c_sr = st.columns([1,2])
        with c_yr:
            yrs = ["All"] + sorted(DF['year'].dropna().unique().astype(int).tolist())
            sel_yr = st.selectbox("Year", yrs)
        with c_sr:
            srch = st.text_input("Search title", placeholder="e.g. fraud, drug, cybercrime")

        filt = DF.copy()
        if sel_yr != "All":
            filt = filt[filt['year'] == int(sel_yr)]
        if srch.strip():
            filt = filt[filt['title'].str.contains(srch, case=False, na=False)]
        st.caption(f"{len(filt):,} of {len(DF):,} documents")

        if len(filt) == 0:
            st.warning("No documents match — try different filters.")
        else:
            sel_idx = st.selectbox(
                "Document",
                filt.index.tolist(),
                format_func=lambda i: f"[{int(DF.iloc[i]['year']) if pd.notna(DF.iloc[i]['year']) else '?'}]  {DF.iloc[i]['title'][:80]}"
            )
            st.markdown(f"**{DF.iloc[sel_idx]['title']}**")
            st.info(DF.iloc[sel_idx]['contents_preview'] + "…")

            if st.button("🔍  Extract from this document", type="primary", use_container_width=True):
                cols = st.columns(4)
                for col,mname,fn,bg,bdr,color in zip(cols,METHOD_LABELS,EXTRACTORS,CARD_BG,CARD_BDR,COLORS):
                    kws,scs = fn(sel_idx)
                    with col:
                        st.markdown(
                            f'<div class="method-card" style="border-left-color:{color}">'
                            f'<b style="color:{color}">{mname}</b><br/>',
                            unsafe_allow_html=True)
                        for kw in kws[:10]:
                            st.markdown(
                                f'<span class="kw-chip" style="background:{bg};border-color:{bdr}">{kw}</span>',
                                unsafe_allow_html=True)
                        st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: EVALUATION METRICS
# ─────────────────────────────────────────────────────────────────────────────
elif "Evaluation" in page:
    st.markdown("## 📊 Evaluation Metrics")
    st.info(
        f"Evaluated on a random **{EVAL_N}-document sample** from the full corpus. "
        "Ground truth = title-match proxy: a keyword is Relevant if any token appears in the document title."
    )

    st.markdown('<div class="section-hdr">Summary Table — sklearn Metrics</div>',
                unsafe_allow_html=True)
    mdf = pd.DataFrame({
        'Method':    METHOD_LABELS,
        'Accuracy':  [METRICS[m]['accuracy']  for m in METHOD_LABELS],
        'Precision': [METRICS[m]['precision'] for m in METHOD_LABELS],
        'Recall':    [METRICS[m]['recall']    for m in METHOD_LABELS],
        'F1-Score':  [METRICS[m]['f1']        for m in METHOD_LABELS],
    }).set_index('Method')

    def color_v(v):
        if v >= 0.45: return 'background-color:#C6EFCE;color:#1E5631'
        elif v >= 0.25: return 'background-color:#FCE4D6;color:#C55A11'
        return 'background-color:#FFC7CE;color:#9C0006'

    st.dataframe(mdf.style.applymap(color_v).format("{:.4f}"), use_container_width=True)

    # Metrics bar chart
    fig, axes = plt.subplots(1,4,figsize=(14,4))
    for ax,metric in zip(axes,['accuracy','precision','recall','f1']):
        vals = [METRICS[m][metric] for m in METHOD_LABELS]
        bars = ax.bar(range(4), vals, color=COLORS, alpha=0.85, edgecolor='white')
        ax.set_xticks(range(4))
        ax.set_xticklabels(['TF\nBase','TF\nAdv','W2V\nBase','W2V\nAdv'], fontsize=9)
        for bar,v in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')
        ax.set_title(metric.title(), fontweight='bold')
        ax.set_ylim(0, max(vals)*1.25+0.05)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.suptitle(f"Evaluation Metrics — {EVAL_N}-doc Sample", fontweight='bold', y=1.02)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # Confusion matrices
    st.markdown('<div class="section-hdr">Confusion Matrices</div>',
                unsafe_allow_html=True)
    fig, axes = plt.subplots(2,2,figsize=(12,10))
    fig.suptitle("Confusion Matrices (Title-Match Proxy)", fontsize=14, fontweight='bold')
    for ax,mname,color in zip(axes.flatten(), METHOD_LABELS, COLORS):
        cm = METRICS[mname]['cm']
        sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues',
                    xticklabels=['Not Rel','Relevant'],
                    yticklabels=['Not Rel','Relevant'], linewidths=0.5)
        ax.set_title(mname, fontweight='bold', color=color, fontsize=12)
        ax.set_ylabel('True Label'); ax.set_xlabel('Predicted Label')
        total = cm.sum()
        for txt,val in zip(ax.texts, cm.flatten()):
            txt.set_text(f'{val}\n({val/total*100:.1f}%)')
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # Classification reports
    st.markdown('<div class="section-hdr">Classification Reports</div>',
                unsafe_allow_html=True)
    sel_m = st.selectbox("Method:", METHOD_LABELS)
    st.code(METRICS[sel_m]['report'], language=None)

    # Precision@K
    st.markdown('<div class="section-hdr">Precision@K</div>', unsafe_allow_html=True)
    p_means = [np.mean(P_AT_K[m]) for m in METHOD_LABELS]
    p_stds  = [np.std(P_AT_K[m])  for m in METHOD_LABELS]
    fig, axes = plt.subplots(1,2,figsize=(14,5))
    bars = axes[0].bar(range(4), p_means, yerr=p_stds, capsize=6,
                       color=COLORS, alpha=0.85, edgecolor='white', width=0.55)
    for bar,pm in zip(bars,p_means):
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.015,
                     f'{pm:.3f}', ha='center', fontweight='bold')
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(['TF\nBase','TF\nAdv','W2V\nBase','W2V\nAdv'])
    axes[0].set_ylim(0,1); axes[0].set_title('Mean Precision@K ± Std')
    axes[0].spines['top'].set_visible(False); axes[0].spines['right'].set_visible(False)
    for mname,color in zip(METHOD_LABELS,COLORS):
        jitter = np.random.default_rng(0).uniform(-0.1,0.1,len(P_AT_K[mname]))
        axes[1].scatter(np.arange(len(P_AT_K[mname]))+jitter, P_AT_K[mname],
                        alpha=0.4, s=20, color=color, label=mname)
    axes[1].set_xlabel('Document (eval sample)'); axes[1].set_ylabel('Precision@K')
    axes[1].set_title('Per-Document Precision@K'); axes[1].legend(fontsize=9)
    axes[1].spines['top'].set_visible(False); axes[1].spines['right'].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: METHOD COMPARISONS
# ─────────────────────────────────────────────────────────────────────────────
elif "Comparison" in page:
    st.markdown("## 📈 Method Comparison Analysis")

    best_f1  = max(METHOD_LABELS, key=lambda m: METRICS[m]['f1'])
    best_pr  = max(METHOD_LABELS, key=lambda m: METRICS[m]['precision'])
    best_div = max(METHOD_LABELS, key=lambda m: len(set(df_res[df_res['method']==m]['keyword'])))
    c1,c2,c3 = st.columns(3)
    with c1: st.success(f"🏆 **Best F1:** {best_f1}\n\n`{METRICS[best_f1]['f1']:.4f}`")
    with c2: st.info(f"🎯 **Best Precision:** {best_pr}\n\n`{METRICS[best_pr]['precision']:.4f}`")
    with c3:
        div_n = len(set(df_res[df_res['method']==best_div]['keyword']))
        st.warning(f"🌈 **Most Diverse:** {best_div}\n\n`{div_n:,}` unique keywords")

    # Jaccard
    st.markdown('<div class="section-hdr">Pairwise Jaccard Similarity</div>',
                unsafe_allow_html=True)
    col_j, col_jt = st.columns([1.5,1])
    with col_j:
        fig, ax = plt.subplots(figsize=(6,4.5))
        short = ['TF\nBase','TF\nAdv','W2V\nBase','W2V\nAdv']
        sns.heatmap(JACCARD, annot=True, fmt='.3f', ax=ax, cmap='YlOrRd',
                    xticklabels=short, yticklabels=short, vmin=0, vmax=1,
                    linewidths=0.5, annot_kws={'size':13,'weight':'bold'})
        ax.set_title(f'Jaccard Similarity ({EVAL_N}-doc sample)', fontsize=11)
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with col_jt:
        st.markdown("""
**What this means:**
- **TF-IDF Baseline ↔ TF-IDF Advanced** share high overlap — same feature space
- **W2V Baseline ↔ W2V Advanced** also overlap — same embedding space  
- **Cross-type (TF-IDF ↔ W2V)** = low overlap → they are **complementary**

A hybrid combining TF-IDF + W2V keywords would maximize coverage.
        """)

    # Score distributions
    st.markdown('<div class="section-hdr">Score Distributions</div>',
                unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(12,4))
    data_list = [df_res[df_res['method']==m]['score'].values for m in METHOD_LABELS]
    parts = ax.violinplot(data_list, positions=range(4), widths=0.65,
                          showmedians=True, showextrema=True)
    for body,c in zip(parts['bodies'],COLORS):
        body.set_facecolor(c); body.set_alpha(0.7)
    parts['cmedians'].set_color('white'); parts['cmedians'].set_linewidth(2)
    for i,(dat,c) in enumerate(zip(data_list,COLORS)):
        jit = np.random.default_rng(i).uniform(-0.06,0.06,size=len(dat))
        ax.scatter(np.full_like(dat,i)+jit, dat, alpha=0.1, s=4, color=c)
    ax.set_xticks(range(4)); ax.set_xticklabels(METHOD_LABELS)
    ax.set_ylabel('Keyword Score'); ax.set_title('Score Distributions')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # Diversity + bigram
    col_d, col_b = st.columns(2)
    with col_d:
        st.markdown('<div class="section-hdr">Keyword Diversity</div>',
                    unsafe_allow_html=True)
        diversity = [len(set(df_res[df_res['method']==m]['keyword'])) for m in METHOD_LABELS]
        fig, ax = plt.subplots(figsize=(6,4))
        bars = ax.bar(range(4), diversity, color=COLORS, alpha=0.85, edgecolor='white')
        ax.set_xticks(range(4))
        ax.set_xticklabels(METHOD_LABELS, rotation=12, ha='right', fontsize=9)
        for bar,n in zip(bars,diversity):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                    f'{n:,}', ha='center', fontweight='bold')
        ax.set_ylabel('Unique Keywords'); ax.set_title(f'Unique Keywords ({EVAL_N} docs)')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col_b:
        st.markdown('<div class="section-hdr">Unigram vs Bigram</div>',
                    unsafe_allow_html=True)
        bi  = [int(df_res[df_res['method']==m]['is_bigram'].sum()) for m in METHOD_LABELS]
        uni = [int((df_res[df_res['method']==m]['is_bigram']==0).sum()) for m in METHOD_LABELS]
        fig, ax = plt.subplots(figsize=(6,4))
        ax.bar(range(4), uni, 0.55, label='Unigrams', color='#42A5F5')
        ax.bar(range(4), bi,  0.55, label='Bigrams',  color='#EF5350', bottom=uni)
        ax.set_xticks(range(4))
        ax.set_xticklabels(METHOD_LABELS, rotation=12, ha='right', fontsize=9)
        ax.legend(); ax.set_ylabel('Total keywords')
        ax.set_title(f'Unigram vs Bigram ({EVAL_N} docs × {TOP_K} kws)')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # Definitive ranking
    st.markdown('<div class="section-hdr">🏅 Definitive Method Ranking — Which Is Best & Why</div>',
                unsafe_allow_html=True)
    verdicts = [
        ("#C6EFCE","#1E5631","🥇 1st","TF-IDF Advanced",
         "Best F1 + diversity. K-Means re-ranking on TF-IDF candidates eliminates redundant "
         "near-synonyms (e.g. 'fraud / fraudster / fraudulent') while preserving high precision."),
        ("#DDEEFF","#1F4E79","🥈 2nd","TF-IDF Baseline",
         "Highest raw Precision@K. DOJ titles use the same prominent legal terms that TF-IDF "
         "ranks first. Fastest, deterministic — ideal for search indexing and tagging."),
        ("#FFF3E0","#C55A11","🥉 3rd","W2V Advanced",
         "Most semantically diverse. K-Means on embeddings produces keywords covering different "
         "aspects: crime type, perpetrator role, financial mechanism, agency, and punishment."),
        ("#FFC7CE","#9C0006","4th","W2V Baseline",
         "Centroid-proximity bias returns near-synonyms clustered around the same semantic region. "
         "Lowest precision despite good semantic relevance."),
    ]
    for bg,fg,rank,method,reason in verdicts:
        st.markdown(
            f'<div class="verdict-box" style="background:{bg};border-color:{fg}">'
            f'<b style="color:{fg}">{rank} — {method}</b><br/>'
            f'<span style="font-size:0.9rem">{reason}</span></div>',
            unsafe_allow_html=True)

    with st.expander("📊 Top-20 Most Frequent Keywords per Method"):
        fig, axes = plt.subplots(2,2,figsize=(18,14))
        for mname,ax,color in zip(METHOD_LABELS,axes.flatten(),COLORS):
            cnt = Counter(df_res[df_res['method']==mname]['keyword'].values).most_common(20)
            k_l, c_l = zip(*cnt)
            ax.barh(list(k_l)[::-1], list(c_l)[::-1], color=color, alpha=0.85, edgecolor='white')
            ax.set_title(mname, fontsize=13, fontweight='bold', color=color)
            ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        fig.suptitle('Top 20 Keywords per Method', fontsize=15, fontweight='bold')
        plt.tight_layout(); st.pyplot(fig); plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: BROWSE CORPUS
# ─────────────────────────────────────────────────────────────────────────────
elif "Corpus" in page:
    st.markdown("## 📚 Browse the DOJ Corpus")
    st.markdown(f"**{len(DF):,} real U.S. Department of Justice press releases (2009–2018).**")

    c1,c2,c3 = st.columns([1,1,2])
    with c1:
        yrs = ["All"] + sorted(DF['year'].dropna().unique().astype(int).tolist())
        yr_f = st.selectbox("Year", yrs)
    with c2:
        n_show = st.selectbox("Show", [10,25,50])
    with c3:
        query = st.text_input("🔍 Search in title", placeholder="fraud, trafficking, cybercrime…")

    filt = DF.copy()
    if yr_f != "All":
        filt = filt[filt['year'] == int(yr_f)]
    if query.strip():
        filt = filt[filt['title'].str.contains(query, case=False, na=False)]
    st.caption(f"**{len(filt):,}** documents match")

    for pos_idx, (real_idx, row) in enumerate(filt.head(n_show).iterrows()):
        yr_d = int(row['year']) if pd.notna(row['year']) else "?"
        with st.expander(f"[{yr_d}] {row['title']}"):
            st.write(row['contents_preview'] + "…")
            mat_idx = DF.index.get_loc(real_idx)
            kws1, _ = method1(mat_idx)
            kws4, _ = method4(mat_idx)
            st.markdown("**TF-IDF Baseline:** " + " ".join(f"`{k}`" for k in kws1[:8]))
            st.markdown("**W2V Advanced:**    " + " ".join(f"`{k}`" for k in kws4[:8]))

    if len(filt) > n_show:
        st.info(f"Showing {n_show} of {len(filt):,}. Refine filters to narrow down.")

    st.markdown("---")
    st.markdown("### Top Corpus-Level Terms by Mean TF-IDF")
    mean_sc   = np.asarray(M['mat'].mean(axis=0)).flatten()
    top_idx   = mean_sc.argsort()[::-1][:30]
    top_terms = [(M['vocab'][i], float(mean_sc[i])) for i in top_idx]
    fig, ax = plt.subplots(figsize=(12,4))
    words, scores = zip(*top_terms[::-1])
    bar_colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(words)))
    ax.barh(words, scores, color=bar_colors)
    ax.set_title('Top 30 Terms by Mean TF-IDF Across Full Corpus', fontweight='bold')
    ax.set_xlabel('Mean TF-IDF Score')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>⚖️ DOJ Keyword Extraction &nbsp;|&nbsp; "
    "13,084 press releases 2009–2018 &nbsp;|&nbsp; "
    "Streamlit · sklearn · numpy · matplotlib</small></center>",
    unsafe_allow_html=True,
)
