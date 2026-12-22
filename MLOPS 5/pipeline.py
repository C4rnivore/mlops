import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.datasets import load_digits
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
NAME = "even-digit"
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///registry.db"))
client = MlflowClient()


def prepare():
    data = load_digits(as_frame=True).frame
    data.target = (data.target % 2 == 0).astype(int)
    reference, rest = train_test_split(data, train_size=600, random_state=42)
    # Смена яркости сканера. Метки и разбиение не зависят от яркости.
    rest = rest.copy()
    rest.iloc[:, :-1] *= 0.45
    current, test = train_test_split(rest, train_size=600, random_state=42)
    for name, frame in zip(("reference", "current", "test"), (reference, current, test)):
        frame.to_csv(f"{name}.csv", index=False)


def drift():
    def brightness(name):
        return pd.read_csv(f"{name}.csv").drop(columns="target").values.mean()

    delta = abs(brightness("current") / brightness("reference") - 1)
    print(f"Brightness change: {delta:.4f}")
    return delta > float(os.getenv("DRIFT_THRESHOLD", "0.2"))


def version(stage):
    return next(iter(client.get_latest_versions(NAME, stages=[stage])), None)


def train(source):
    from pycaret.classification import ClassificationExperiment

    exp = ClassificationExperiment()
    exp.setup(data=pd.read_csv(f"{source}.csv"), target="target", session_id=42,
              fold=3, n_jobs=1, html=False, verbose=False, log_experiment=True,
              experiment_name=NAME, log_plots=False)
    best = exp.compare_models(include=["lr", "rf", "et", "knn"], sort="F1",
                              verbose=False, errors="raise")
    table = exp.pull()
    table.to_csv(f"{source}_cv.csv", index=False)
    holdout = exp.predict_model(best, verbose=False)
    score = f1_score(holdout.target, holdout.prediction_label)
    model = exp.finalize_model(best)
    exp.save_model(model, "best_model", verbose=False)
    while mlflow.active_run():
        mlflow.end_run()
    mlflow.set_experiment(NAME)
    with mlflow.start_run(run_name=source) as run:
        mlflow.log_params(best.get_params())
        mlflow.log_metrics({"holdout_f1": score, "cv_f1": float(table.iloc[0]["F1"])})
        mlflow.log_artifact(f"{source}_cv.csv")
        mlflow.sklearn.log_model(exp.load_model("best_model", verbose=False), "model")
        Path(f"{source}.run").write_text(run.info.run_id)


def register(source):
    run_id = Path(f"{source}.run").read_text()
    score = client.get_run(run_id).data.metrics["holdout_f1"]
    if score < float(os.getenv("MIN_F1", "0.85")):
        raise ValueError(f"Holdout F1 = {score:.3f}")
    item = mlflow.register_model(f"runs:/{run_id}/model", NAME)
    stage = "Production" if source == "reference" else "Staging"
    client.transition_model_version_stage(NAME, item.version, stage, archive_existing_versions=True)
    print(stage, item.version, score)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "init":
        prepare()
        train("reference")
        register("reference")
    elif action == "check":
        sys.exit(0 if drift() else 42)
    elif action == "train":
        train("current")
    elif action == "register":
        register("current")
