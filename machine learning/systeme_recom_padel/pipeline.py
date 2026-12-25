from preprocessing import load_data, build_features
from train import train_svd, knn_predict, svd_predict, ensemble_predict
from evaluate import evaluate_model
from sklearn.model_selection import train_test_split
import mlflow

DATA_PATH = "C://Users//MSI-PC//Documents//systeme_recom_padel//data_player.csv"

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Padel_Recommendation_System")

DATA_PATH = os.path.join(os.path.dirname(__file__), "data_player.csv")
os.makedirs("models", exist_ok=True)
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

def run():
    print("=== PIPELINE ===")

    with mlflow.start_run(run_name="Full_Pipeline"):

        # 1. Load data
        df, X, scaler, feats = load_data(DATA_PATH)
        mlflow.log_param("data_path", DATA_PATH)
        mlflow.log_param("n_players", len(df))
        mlflow.log_param("n_features", len(feats))

        # 2. Train SVD
        svd, X_svd = train_svd(X)

        # 🔥 SAVE MODELS (IMPORTANT)
        joblib.dump(svd, "models/svd_model.pkl")
        joblib.dump(scaler, "models/scaler.pkl")

        mlflow.log_artifact("models/svd_model.pkl")
        mlflow.log_artifact("models/scaler.pkl")

        # Ground truth
        ground_truth = {i: i + 1 for i in range(len(df) - 1)}
        indices = list(ground_truth.keys())
        train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)

        print("\nEvaluation...")

        # KNN
        knn_scores = evaluate_model(
            test_idx,
            lambda i: knn_predict(i, X, df),
            ground_truth
        )
        for k, v in knn_scores.items():
            mlflow.log_metric(f"knn_{k}", v)

        # SVD
        svd_scores = evaluate_model(
            test_idx,
            lambda i: svd_predict(i, X_svd, df),
            ground_truth
        )
        for k, v in svd_scores.items():
            mlflow.log_metric(f"svd_{k}", v)

        # Ensemble
        ens_scores = evaluate_model(
            test_idx,
            lambda i: ensemble_predict(i, X, X_svd, df),
            ground_truth
        )
        for k, v in ens_scores.items():
            mlflow.log_metric(f"ens_{k}", v)

        print("DONE.")

if __name__ == "__main__":
    run()
