import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "experiments" / "automl_experiments.db"
REGISTRY_DIR = ROOT / "models" / "registry"


def initialize_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                target_column TEXT NOT NULL,
                task TEXT NOT NULL,
                dataset_rows INTEGER,
                dataset_columns INTEGER,
                best_model TEXT NOT NULL,
                accuracy REAL,
                f1_score REAL,
                r2_score REAL,
                mae REAL,
                cv_score REAL,
                cv_folds INTEGER,
                best_params TEXT,
                model_comparison TEXT,
                artifact_path TEXT
            )
        """)
        connection.commit()


def log_experiment(result, dataset_name, target, rows, columns):
    initialize_database()

    experiment_id = uuid.uuid4().hex[:12]
    best = result["best_model"]
    task = result["task"]

    accuracy = best.get("accuracy")
    f1 = best.get("f1_score")
    r2 = best.get("r2_score")
    mae = best.get("mae")

    comparison = []

    for item in result["results"]:
        comparison.append({
            key: value
            for key, value in item.items()
            if key != "pipeline"
        })

    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)

    artifact = REGISTRY_DIR / f"{experiment_id}.joblib"
    joblib.dump(best["pipeline"], artifact)

    record = (
        experiment_id,
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        str(dataset_name),
        str(target),
        str(task),
        int(rows),
        int(columns),
        str(best["name"]),
        float(accuracy) if accuracy is not None else None,
        float(f1) if f1 is not None else None,
        float(r2) if r2 is not None else None,
        float(mae) if mae is not None else None,
        float(best["cv_score"]) if best.get("cv_score") is not None else None,
        int(result.get("cv_folds", 0)),
        json.dumps(best.get("best_params", {}), default=str),
        json.dumps(comparison, default=str),
        str(artifact.relative_to(ROOT))
    )

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            INSERT INTO experiments (
                experiment_id, created_at, dataset_name,
                target_column, task, dataset_rows, dataset_columns,
                best_model, accuracy, f1_score, r2_score, mae,
                cv_score, cv_folds, best_params,
                model_comparison, artifact_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, record)
        connection.commit()

    return experiment_id


def get_experiment_history():
    initialize_database()

    with sqlite3.connect(DB_PATH) as connection:
        return pd.read_sql_query(
            "SELECT * FROM experiments ORDER BY created_at DESC",
            connection
        )
