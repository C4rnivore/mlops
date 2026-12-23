import json
from pathlib import Path
from threading import Event
import sys

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from prometheus_client import Gauge, start_http_server
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


class Monitor:
    def __init__(self):
        data = pd.read_csv(
            Path(__file__).with_name("titanic.csv"),
            usecols=["survived", "pclass", "sex", "age", "sibsp", "parch", "fare"],
        ).rename(columns={"survived": "target"})
        data["sex"] = data["sex"].map({"female": 0, "male": 1})
        train, test = train_test_split(data, test_size=0.4, random_state=42)
        median_age = train.age.median()
        for frame in (train, test):
            frame["age"] = frame.age.fillna(median_age)
        self.model = RandomForestClassifier(n_estimators=200, random_state=42)
        self.model.fit(train.drop(columns="target"), train.target)
        self.reference = train
        self.current = test.copy()
        self.current["fare"] *= 1.5

    def detect(self):
        report = Report(metrics=[DataDriftPreset(drift_share=0.1)])
        report.run(reference_data=self.reference, current_data=self.current)
        report.save_html("drift.html")
        summary, details = [m["result"] for m in report.as_dict()["metrics"]]
        return dict(dataset=summary["dataset_drift"], columns={
            name: info["drift_score"]
            for name, info in details["drift_by_columns"].items()
            if info["drift_detected"]
        })

    def evaluate(self):
        y = self.current.target
        prediction = self.model.predict(self.current.drop(columns="target"))
        groups = {}
        for sex, rows in self.current.groupby("sex"):
            mask = self.current.sex == sex
            groups[int(sex)] = dict(n=len(rows), positive_rate=prediction[mask].mean(),
                                    recall=recall_score(y[mask], prediction[mask]),
                                    precision=precision_score(y[mask], prediction[mask]))
        gaps = {key: abs(groups[0][key] - groups[1][key])
                for key in ("positive_rate", "recall")}
        return dict(drift=self.detect(), f1=f1_score(y, prediction), groups=groups, gaps=gaps)


if __name__ == "__main__":
    result = Monitor().evaluate()
    print(json.dumps(result, indent=2))
    if "--once" not in sys.argv:
        Gauge("classifier_f1", "F1 on shifted data").set(result["f1"])
        start_http_server(8000)
        Event().wait()
