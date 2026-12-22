import os
import shlex
from datetime import datetime, timezone
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator

root = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
python = shlex.quote(os.getenv("MODEL_PYTHON", str(root / ".venv/bin/python")))


def step(action):
    return BashOperator(task_id=action, cwd=str(root), skip_on_exit_code=42,
                        bash_command=f"{python} pipeline.py {action}")


with DAG("digits_retraining", schedule="@daily", catchup=False, max_active_runs=1,
         start_date=datetime(2024, 1, 1, tzinfo=timezone.utc)) as dag:
    step("check") >> step("train") >> step("register")
