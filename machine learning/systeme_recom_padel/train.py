from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def train_svd(X, n_components=6):
    max_comp = X.shape[1] - 1
    n_components = min(n_components, max_comp)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    X_svd = svd.fit_transform(X)
    return svd, X_svd

def apply_heuristics(idx, sims, df):
    player = df.iloc[idx]

    # 1. Filtre Genre (Strict)
    gender_mask = (df["gender"] == player["gender"]).values
    sims = sims * gender_mask

    # 2. Bonus Position complementaire (+25%)
    pos_bonus = (df["court_position"] != player["court_position"]).values.astype(float) * 0.25
    sims = sims + pos_bonus

    # 3. Proximite Competitive (decroissance exponentielle)
    rank_diff = np.abs(df["ranking"].values - player["ranking"])
    competitive_factor = np.exp(-rank_diff / 40.0)
    sims = sims * competitive_factor

    # 4. Bonus activite similaire
    activity_diff = np.abs(df["played_match"].values - player["played_match"])
    activity_bonus = np.where(activity_diff < 20, 0.05, 0.0)
    sims = sims + activity_bonus

    # Supprimer l'auto-recommandation
    sims[idx] = -1

    return sims

def knn_predict(idx, X, df):
    sims = cosine_similarity([X[idx]], X)[0]
    sims = apply_heuristics(idx, sims, df)
    order = sims.argsort()[::-1][:20]
    return [(i, sims[i]) for i in order]

def svd_predict(idx, X_svd, df):
    sims = cosine_similarity([X_svd[idx]], X_svd)[0]
    sims = apply_heuristics(idx, sims, df)
    order = sims.argsort()[::-1][:20]
    return [(i, sims[i]) for i in order]

def ensemble_predict(idx, X, X_svd, df, alpha=0.5):
    sims1 = cosine_similarity([X[idx]], X)[0]
    sims2 = cosine_similarity([X_svd[idx]], X_svd)[0]

    sims1[idx] = -1
    sims2[idx] = -1

    def normalize(arr):
        valid = arr[arr >= 0]
        if len(valid) == 0:
            return np.zeros_like(arr)
        mn, mx = valid.min(), valid.max()
        if mx - mn < 1e-7:
            return np.zeros_like(arr)
        res = (arr - mn) / (mx - mn)
        res[idx] = -1
        return res

    fusion = alpha * normalize(sims1) + (1 - alpha) * normalize(sims2)
    fusion = apply_heuristics(idx, fusion, df)

    order = fusion.argsort()[::-1][:20]
    return [(i, fusion[i]) for i in order]
