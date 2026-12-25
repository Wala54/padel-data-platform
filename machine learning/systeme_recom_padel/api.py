from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pickle
import numpy as np
import os
import mlflow
from train import knn_predict, svd_predict, ensemble_predict

app = FastAPI(title="Padel Recommendation API")

# ================= MLflow =================
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Padel_Recommendation_System")

# ================= Paths =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ================= Globals =================
df = None
X_scaled = None
X_svd = None
player_names = []
name_to_idx = {}

# ================= Load Models =================
def load_models():
    global df, X_scaled, X_svd, player_names, name_to_idx

    try:
        with open(os.path.join(MODELS_DIR, "player_data.pkl"), "rb") as f:
            data = pickle.load(f)

        with open(os.path.join(MODELS_DIR, "X_svd.pkl"), "rb") as f:
            X_svd = pickle.load(f)

        df = data["df"]
        X_scaled = data["X_scaled"]

        # 🔥 FIX IMPORTANT: garder l’ordre original (pas sorted)
        player_names = list(df["player_name"])
        name_to_idx = {n: i for i, n in enumerate(player_names)}

        print("[OK] Modèles chargés avec succès")

    except Exception as e:
        print(f"[ERROR] Chargement échoué : {e}")

# 🔥 Chargement au démarrage
@app.on_event("startup")
def startup_event():
    load_models()

# ================= Request Schema =================
class RecommendRequest(BaseModel):
    player_name: str
    model: str = "ensemble"
    top_n: int = 5

# ================= Prediction Endpoint =================
@app.post("/predict")
def recommend_api(req: RecommendRequest):

    if df is None:
        return {"error": "Modèles non chargés"}

    # 🔥 MLflow trace propre (au lieu du décorateur buggué)
    with mlflow.start_run(run_name="API_Predict", nested=True):

        mlflow.log_param("input_player", req.player_name)
        mlflow.log_param("model", req.model)
        mlflow.log_param("top_n", req.top_n)

        matches = [n for n in player_names if req.player_name.lower() in n.lower()]

        if not matches:
            return {"error": f"Joueur '{req.player_name}' non trouvé"}

        player_name = matches[0]
        pidx = name_to_idx[player_name]

        # ================= MODEL SELECTION =================
        if req.model == "knn":
            recs = knn_predict(pidx, X_scaled, df)
        elif req.model == "svd":
            recs = svd_predict(pidx, X_svd, df)
        else:
            recs = ensemble_predict(pidx, X_scaled, X_svd, df)

        recs = recs[:req.top_n]

        # 🔥 log metrics simple
        mlflow.log_metric("num_recommendations", len(recs))

        return {
            "query_player": player_name,
            "model": req.model,
            "recommendations": [
                {
                    "rank": r + 1,
                    "player": df.iloc[cidx]["player_name"],
                    "position": df.iloc[cidx]["court_position"],
                    "ranking": int(df.iloc[cidx]["ranking"]),
                    "score": float(round(score, 4))
                }
                for r, (cidx, score) in enumerate(recs)
            ]
        }

# ================= UI =================
@app.get("/", response_class=HTMLResponse)
def ui(request: Request):

    options = "".join([f'<option value="{p}">{p}</option>' for p in player_names])

    html_content = """REPLACE_OPTIONS"""

    html_content = html_content.replace("REPLACE_OPTIONS", options)

    return HTMLResponse(content=html_content)

# ================= Run =================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)