from pipeline import run
import subprocess

if __name__ == "__main__":
    run()  # training pipeline

    # launch API automatically
    subprocess.run(["uvicorn", "api:app", "--reload"])