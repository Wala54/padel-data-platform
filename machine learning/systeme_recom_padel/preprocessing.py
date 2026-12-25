import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

FINAL_FEATS = [
    "ranking", "points", "experience", "victory_rate", "player_score",
    "gender_enc", "position_enc",
    "played_match", "won_match",
    "2020_played_matchs", "2020_victory_rate",
    "matches_played_2019", "win_rate_2019",
    "titles_won_2019"
]

FEAT_WEIGHTS = {
    "ranking": 4.0,
    "points": 2.5,
    "player_score": 2.0,
    "victory_rate": 2.0,
    "won_match": 1.5,
    "experience": 1.2,
    "gender_enc": 1.0,
    "position_enc": 1.0
}

def load_data(path):
    df = pd.read_csv(path)

    df["height"] = df["height"].astype(str).str.replace(",", ".").astype(float)

    df["gender_enc"] = (df["gender"] == "Men").astype(int)
    df["position_enc"] = (df["court_position"] == "Left").astype(int)

    df["player_score"] = (
        (1 / (df["ranking"] + 1)) * 500 +
        (df["victory_rate"] * 100) +
        (df["experience"] * 5)
    )

    cols_to_fix = FINAL_FEATS + ["ranking", "points", "played_match", "won_match"]
    for col in cols_to_fix:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    df = df.sort_values("player_name").reset_index(drop=True)
    return df


def build_features(df):
    existing_feats = [f for f in FINAL_FEATS if f in df.columns]

    X = SimpleImputer(strategy="median").fit_transform(df[existing_feats])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    W = np.array([FEAT_WEIGHTS.get(f, 1.0) for f in existing_feats])
    X_weighted = X_scaled * W

    # FIX: retourne aussi existing_feats pour que main.py puisse logger n_features
    return X_weighted, scaler, existing_feats
