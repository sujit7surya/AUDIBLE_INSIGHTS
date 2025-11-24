import os
import json
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

DATA = "data/books_merged.parquet"
MODELS = "models"
TFV = os.path.join(MODELS, "tfidf_vectorizer.pkl")
SIM = os.path.join(MODELS, "content_sim_csr.npz")
KMEANS = os.path.join(MODELS, "kmeans_model.pkl")

def build_text_corpus(df: pd.DataFrame) -> pd.Series:
    # Title + author + genre + description for richer content signal
    # Keep it robust even if any field is missing
    def safe(x): return x if isinstance(x, str) else ""
    return (df["title"].apply(safe) + " [SEP] " +
            df["author"].apply(safe) + " [SEP] " +
            df["genre"].apply(safe) + " [SEP] " +
            df["description"].apply(safe))

def main():
    os.makedirs(MODELS, exist_ok=True)
    if not os.path.isfile(DATA):
        raise FileNotFoundError(f"{DATA} not found. Run prepare_data first.")

    df = pd.read_parquet(DATA)
    df = df.reset_index(drop=True)

    text = build_text_corpus(df)

    tfidf = TfidfVectorizer(
        max_features=100000,
        ngram_range=(1,2),
        min_df=2
    )
    X = tfidf.fit_transform(text)

    # Cosine similarity via (X * X.T) on L2-normalized TF-IDF is safe (scikit does L2 by default).
    # But building full dense sim is memory heavy. We'll store the normalized matrix X and compute
    # top-k on demand in the app, OR precompute a sparsified top-K.
    # To keep it simple and safe memory-wise, we’ll just persist X and tfidf.
    # (If you insist on precomputing, do a top-k for each row and save a CSR.)
    joblib.dump(tfidf, TFV)
    # Store X as a sparse NPZ
    sparse.save_npz(SIM, X)

    # Optional clustering (helps “cluster-based” recs)
    # Use a small K to avoid overfitting if data is small
    k = min(50, max(5, X.shape[0] // 500))  # heuristic
    if k >= 5:
        km = KMeans(n_clusters=k, n_init="auto", random_state=42)
        labels = km.fit_predict(X)
        joblib.dump(km, KMEANS)
        df.assign(cluster=labels).to_parquet("data/books_with_clusters.parquet", index=False)
    else:
        # If dataset is too small, skip clustering gracefully
        if os.path.exists(KMEANS):
            os.remove(KMEANS)

    print("OK: trained TF-IDF, saved sparse matrix, clustering optional.")

if __name__ == "__main__":
    main()
