import os
import numpy as np
import pandas as pd
import joblib
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

DATA = "data/books_merged.parquet"
DATA_CLU = "data/books_with_clusters.parquet"
TFV = "models/tfidf_vectorizer.pkl"
SIM = "models/content_sim_csr.npz"
KMEANS = "models/kmeans_model.pkl"

class Recommender:
    def __init__(self):
        if not os.path.isfile(DATA):
            raise FileNotFoundError("Run data prep.")
        self.df = pd.read_parquet(DATA).reset_index(drop=True)

        # Load vectorizer + sparse features
        if not (os.path.isfile(TFV) and os.path.isfile(SIM)):
            raise FileNotFoundError("Run model training.")
        self.tfidf = joblib.load(TFV)
        self.X = sparse.load_npz(SIM)

        # Optional clusters
        self.kmeans = joblib.load(KMEANS) if os.path.isfile(KMEANS) else None
        if os.path.isfile(DATA_CLU):
            self.df = pd.read_parquet(DATA_CLU).reset_index(drop=True)

        # Precompute a naive popularity score
        r = self.df.get("rating", pd.Series([0]*len(self.df))).fillna(0)
        n = self.df.get("num_reviews", pd.Series([0]*len(self.df))).fillna(0)
        self.popularity = (r.clip(0,5) * np.log1p(n)).to_numpy()

        # Index by title for quick lookup
        self.title_to_idx = {t.lower(): i for i, t in enumerate(self.df["title"].astype(str))}

    def _top_k_from_vector(self, v, k=10, exclude_idx=None):
        # v is 1 x d sparse row; compute cosine vs X efficiently
        # cosine(Xi, Xj) with L2-normalized TF-IDF ~ dot product
        sims = cosine_similarity(v, self.X, dense_output=False).toarray().ravel()
        if exclude_idx is not None and 0 <= exclude_idx < sims.shape[0]:
            sims[exclude_idx] = -1  # exclude the same item
        top = np.argpartition(-sims, range(min(k, len(sims))))[:k]
        top = top[np.argsort(-sims[top])]
        return list(zip(top, sims[top]))

    def recommend_by_title(self, title, k=10):
        idx = self.title_to_idx.get(str(title).lower())
        if idx is None:
            raise ValueError(f"Title not found: {title}")
        v = self.X[idx]
        ranked = self._top_k_from_vector(v, k+5, exclude_idx=idx)
        return self._rows(ranked, k)

    def recommend_by_cluster(self, title, k=10):
        if self.kmeans is None or "cluster" not in self.df.columns:
            # fall back to content recs
            return self.recommend_by_title(title, k)
        idx = self.title_to_idx.get(str(title).lower())
        if idx is None:
            raise ValueError(f"Title not found: {title}")
        cl = self.df.loc[idx, "cluster"]
        mask = (self.df["cluster"] == cl).to_numpy()
        # score within cluster by popularity
        cand_idx = np.where(mask)[0]
        cand_scores = self.popularity[cand_idx]
        order = cand_idx[np.argsort(-cand_scores)]
        order = [i for i in order if i != idx][:k]
        return self.df.iloc[order][["title","author","rating","num_reviews","price","genre"]]

    def recommend_hybrid(self, title, k=10, alpha=0.7):
        # alpha weights content; (1-alpha) weights popularity
        idx = self.title_to_idx.get(str(title).lower())
        if idx is None:
            raise ValueError(f"Title not found: {title}")
        v = self.X[idx]
        sims = cosine_similarity(v, self.X, dense_output=False).toarray().ravel()
        sims[idx] = 0
        # normalize popularity
        pop = self.popularity.copy()
        if pop.max() > 0:
            pop = pop / pop.max()
        scores = alpha * sims + (1 - alpha) * pop
        top = np.argpartition(-scores, range(min(k+5, len(scores))))[:(k+5)]
        top = top[np.argsort(-scores[top])]
        top = [i for i in top if i != idx][:k]
        return self.df.iloc[top][["title","author","rating","num_reviews","price","genre"]]

    def recommend_by_genre(self, genre, k=10):
        mask = self.df["genre"].astype(str).str.contains(str(genre), case=False, na=False)
        cand = self.df[mask].copy()
        if cand.empty:
            raise ValueError(f"No books found for genre: {genre}")
        # rank by rating * log(1+reviews)
        cand["_score"] = cand["rating"].fillna(0) * np.log1p(cand["num_reviews"].fillna(0))
        cand = cand.sort_values("_score", ascending=False)
        return cand.drop(columns=["_score"]).head(k)[["title","author","rating","num_reviews","price","genre"]]

    def _rows(self, ranked, k):
        idxs = [i for i,_ in ranked][:k]
        return self.df.iloc[idxs][["title","author","rating","num_reviews","price","genre"]]
