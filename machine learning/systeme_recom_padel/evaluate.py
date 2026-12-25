import numpy as np
import mlflow

def precision_at_k(ranked, true_p, k):
    return 1.0 if true_p in [i for i, _ in ranked[:k]] else 0.0

def mrr(ranked, true_p):
    for r, (i, _) in enumerate(ranked[:20], 1):
        if i == true_p:
            return 1.0 / r
    return 0.0

def ndcg_at_k(ranked, true_p, k):
    for r, (i, _) in enumerate(ranked[:k], 1):
        if i == true_p:
            return 1.0 / np.log2(r + 1)
    return 0.0

@mlflow.trace  # FIX: trace ajoutée sur la fonction principale
def evaluate_model(player_indices, rec_func, ground_truth, run_name="eval"):
    """
    player_indices : liste d'indices joueurs à évaluer
    rec_func       : fonction (idx) -> [(idx, score), ...]
    ground_truth   : dict {idx: true_partner_idx}
    run_name       : nom du sous-run MLflow
    """
    res = {"P_1": [], "P_5": [], "P_10": [], "MRR": [], "NDCG_5": []}

    for pidx in player_indices:
        if pidx not in ground_truth:
            continue
        try:
            recs   = rec_func(pidx)
            true_p = ground_truth[pidx]
            res["P_1"].append(precision_at_k(recs, true_p, 1))
            res["P_5"].append(precision_at_k(recs, true_p, 5))
            res["P_10"].append(precision_at_k(recs, true_p, 10))
            res["MRR"].append(mrr(recs, true_p))
            res["NDCG_5"].append(ndcg_at_k(recs, true_p, 5))
        except Exception as e:
            print(f"[WARN] Erreur pour joueur {pidx}: {e}")
            continue

    scores = {k: np.mean(v) if v else 0.0 for k, v in res.items()}

    # Log dans MLflow (nested run)
    with mlflow.start_run(run_name=run_name, nested=True):
        mlflow.log_param("model", run_name)
        mlflow.log_param("n_evaluated", len(player_indices))
        for k, v in scores.items():
            mlflow.log_metric(k, v)

    print(f"\n-- {run_name} -----------------")
    for k, v in scores.items():
        print(f"  {k:<8}: {v:.4f}")

    return scores
