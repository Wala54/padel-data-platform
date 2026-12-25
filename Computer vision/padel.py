import mlflow
import time
import os

# Set tracking URI
mlflow.set_tracking_uri("sqlite:///mlflow.db")

print("🧪 Testing MLflow on Windows...")
print(f"Tracking URI: {mlflow.get_tracking_uri()}")

# Create a test experiment
experiment_name = "test_experiment_windows"
try:
    experiment_id = mlflow.create_experiment(experiment_name)
    print(f"✅ Created experiment: {experiment_name} (ID: {experiment_id})")
except Exception as e:
    print(f"Experiment might already exist: {e}")
    experiment = mlflow.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id if experiment else None

if experiment_id:
    # Start a test run
    with mlflow.start_run(experiment_id=experiment_id, run_name="test_run_simple"):
        print("📝 Logging test parameters and metrics...")
        
        # Log parameters
        mlflow.log_param("test_param_1", 42)
        mlflow.log_param("test_param_2", "hello_world")
        
        # Log metrics
        for i in range(5):
            mlflow.log_metric("test_metric", i * 10, step=i)
            time.sleep(0.1)
        
        # Create a test artifact
        with open("test_artifact.txt", "w") as f:
            f.write("This is a test artifact from Windows MLflow")
        mlflow.log_artifact("test_artifact.txt")
        
        print(f"✅ Test run completed!")
        print(f"   Run ID: {mlflow.active_run().info.run_id}")

print("\n" + "="*50)
print("✅ Test complete! Now check the MLflow UI:")
print("   http://127.0.0.1:5000")
print("   Look for experiment: 'test_experiment_windows'")
print("="*50)