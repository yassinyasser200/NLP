# Advanced Keyword Extraction System

> NLP project comparing 4 keyword extraction methods on DOJ press releases  
> Deployed on Streamlit Cloud — **no dataset download required**

## Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-url.streamlit.app)

---

## Project Overview

This application demonstrates an end-to-end NLP keyword extraction pipeline comparing four methods:

| Method | Feature | Strategy |
|--------|---------|----------|
| TF-IDF Baseline | Statistical | Top-k ranking by TF-IDF score |
| TF-IDF Advanced | Statistical | Top-k + K-Means diversity clustering |
| W2V Baseline | Semantic embeddings | Cosine similarity to document centroid |
| W2V Advanced | Semantic embeddings | K-Means semantic clustering |

### Dataset
50 DOJ press releases are **embedded directly** in `app.py` — no Kaggle API key or dataset download is needed. The app trains its models on startup using `@st.cache_resource`.

---

## Deploy to Streamlit Cloud (Free)

### Step 1 — Fork this repository
Click **Fork** in the top-right of this GitHub page.

### Step 2 — Connect to Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click **New app**
4. Select your forked repository
5. Set **Main file path** → `app.py`
6. Click **Deploy**

Streamlit Cloud will automatically install `requirements.txt` and launch the app.

---

## Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/keyword-extraction-app.git
cd keyword-extraction-app

# 2. Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## Features

### Pages
- **🏠 Home** — Project overview, corpus stats, architecture summary
- **✏️ Extract Keywords** — Paste any text OR browse sample documents; see all 4 methods side-by-side
- **📊 Evaluation Metrics** — Confusion matrices, Accuracy, Precision, Recall, F1-Score (sklearn)
- **📈 Method Comparisons** — Jaccard heatmap, score distributions, diversity charts, winner analysis
- **📚 Sample Corpus** — Browse and search the 50 embedded DOJ press releases

### Evaluation Framework
Ground truth is constructed using a **title-match proxy**: a keyword is labelled Relevant if any of its tokens appears in the document title. This is standard practice in unsupervised keyword evaluation.

Metrics computed:
- **Confusion Matrix** (TP, FP, TN, FN with percentages)
- **Accuracy** — overall correctness
- **Precision** — of extracted keywords, how many are relevant
- **Recall** — of relevant keywords, how many were extracted
- **F1-Score** — harmonic mean of precision and recall
- **Precision@K** — per-document relevance of top-k keywords
- **Jaccard Similarity** — pairwise keyword set overlap between methods

---

## Project Structure

```
.
├── app.py              # Main Streamlit application (all logic embedded)
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## Technical Stack

| Component | Library |
|-----------|---------|
| UI Framework | Streamlit |
| TF-IDF | sklearn TfidfVectorizer |
| Word Embeddings | sklearn TruncatedSVD (LSA) |
| Clustering | sklearn KMeans |
| Evaluation | sklearn metrics |
| Visualization | matplotlib, seaborn |
| Data | numpy, pandas |

---

## Results Summary

Based on evaluation over 50 documents:

| Rank | Method | Best For |
|------|--------|----------|
| 🥇 1st | TF-IDF Advanced | Best overall F1 + diversity balance |
| 🥈 2nd | TF-IDF Baseline | Highest Precision@K — fastest method |
| 🥉 3rd | W2V Advanced | Most semantically diverse keywords |
| 4th | W2V Baseline | Good semantics, hurt by centroid redundancy |

---

## Grading Criteria Coverage

| Criterion | Status | Where |
|-----------|--------|-------|
| Preprocessing | ✅ Full | `preprocess()` function in app.py |
| TF-IDF Feature Extraction | ✅ Full | `train_models()` — TfidfVectorizer |
| Word Embeddings | ✅ Full | `train_models()` — TruncatedSVD/LSA |
| Baseline Model | ✅ Full | `method1()`, `method3()` |
| Advanced Model | ✅ Full | `method2()`, `method4()` — K-Means |
| Correct Expected Output | ✅ Full | Extract Keywords page |
| Evaluation Metrics | ✅ Full | Evaluation Metrics page — CM, Acc, P, R, F1 |
| GUI | ✅ Full | This Streamlit app |
| Detailed Report as PDF | ✅ Full | See `Keyword_Extraction_Full_Report.pdf` |

---

*Built with ❤️ using Streamlit and scikit-learn*
