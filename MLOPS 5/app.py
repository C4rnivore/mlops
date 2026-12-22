import json
import random
from datetime import datetime, timezone
from functools import lru_cache

import mlflow
import pandas as pd
from flask import Flask, request

from pipeline import NAME, ROOT, version

app = Flask(__name__)
LOG = ROOT / "requests.jsonl"


@lru_cache(maxsize=2)
def load(number):
    return mlflow.sklearn.load_model(f"models:/{NAME}/{number}")


@app.post("/predict")
def predict():
    data = request.get_json()
    share = float((ROOT / "traffic.txt").read_text())
    if not 0 <= share <= 1:
        return {"error": "Invalid traffic share"}, 503
    candidate = version("Staging")
    use_b = candidate and random.Random(data["user_id"]).random() < share
    model = candidate if use_b else version("Production")
    features = pd.DataFrame([data["features"]], columns=[f"pixel_{i}_{j}"
                                                        for i in range(8) for j in range(8)])
    prob = float(load(model.version).predict_proba(features)[0, 1])
    result = dict(group="B" if use_b else "A", version=model.version,
                  prediction=int(prob >= 0.5), probability=prob)
    with LOG.open("a", encoding="utf8") as file:
        print(json.dumps({**data, **result, "time": datetime.now(timezone.utc).isoformat()}),
              file=file)
    return result


if __name__ == "__main__":
    app.run()
