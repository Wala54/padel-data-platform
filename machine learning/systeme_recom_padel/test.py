import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Padel_Recommendation_System")

@mlflow.trace
def test_fonction(x):
    return x * 2

result = test_fonction(5)
print("Résultat:", result)
print("Trace envoyée !")