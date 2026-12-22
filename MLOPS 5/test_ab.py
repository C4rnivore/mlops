import json
import shutil
import uuid

import mlflow
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from app import LOG, app
from pipeline import NAME, client, version


def replay():
    batch = uuid.uuid4().hex
    test = pd.read_csv("test.csv")
    with app.test_client() as api:
        for i, row in test.iterrows():
            response = api.post("/predict", json=dict(batch=batch, user_id=i,
                                features=row.drop("target").tolist(), target=int(row.target)))
            if response.status_code != 200:
                raise RuntimeError(response.get_data(as_text=True))
    data = pd.read_json(LOG, lines=True)
    return data[data.batch == batch]


def metrics(frame):
    y, pred = frame.target, frame.prediction
    return dict(n=len(frame), version=int(frame.version.unique().item()),
                accuracy=accuracy_score(y, pred), precision=precision_score(y, pred),
                recall=recall_score(y, pred), f1=f1_score(y, pred),
                auc=roc_auc_score(y, frame.probability),
                matrix=confusion_matrix(y, pred).tolist())


class ABTest:
    def __init__(self, data):
        if set(data.group) != {"A", "B"}:
            raise ValueError("Both stages and a nonzero traffic share for each are required")
        self.a, self.b = [data[data.group == key] for key in "AB"]
        self.correct = data.target == data.prediction
        self.group = data.group

    def analyze(self):
        a, b = metrics(self.a), metrics(self.b)
        p_t = ttest_ind(self.correct.loc[self.a.index].astype(int),
                        self.correct.loc[self.b.index].astype(int), equal_var=False).pvalue
        p_chi = chi2_contingency(pd.crosstab(self.group, self.correct)).pvalue
        promote = p_chi < 0.05 and b["accuracy"] > a["accuracy"] and b["recall"] >= a["recall"]
        return dict(A=a, B=b, p_t=p_t, p_chi=p_chi, promote=bool(promote))


def log_results(report):
    mlflow.set_experiment(f"{NAME}-ab")
    for group in ("A", "B"):
        result = report[group]
        with mlflow.start_run(run_name=f"{group} - version {result['version']}"):
            mlflow.log_metrics({key: result[key] for key in
                                ("accuracy", "precision", "recall", "f1", "auc")})
            mlflow.log_params({"requests": result["n"], "version": result["version"]})
            mlflow.log_dict(report, "report.json")


if __name__ == "__main__":
    report = ABTest(replay()).analyze()
    with open("report.json", "w") as file:
        json.dump(report, file, indent=2)
    log_results(report)
    if report["promote"] and int(version("Staging").version) == report["B"]["version"]:
        client.transition_model_version_stage(NAME, str(report["B"]["version"]),
                                              "Production", archive_existing_versions=True)
        shutil.copyfile("current.csv", "reference.csv")
