import sqlite3
from pathlib import Path

import joblib
import pandas as pd

from app.core.experiment_tracker import DB_PATH, ROOT

REGISTRY_STATUSES = ["Staging", "Production", "Archived"]


def initialize_registry():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS registry_models (
                model_id TEXT PRIMARY KEY,
                experiment_id TEXT UNIQUE NOT NULL,
                model_name TEXT NOT NULL,
                task TEXT NOT NULL,
                version INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'Staging',
                artifact_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                dataset_name TEXT,
                accuracy REAL,
                f1_score REAL,
                r2_score REAL,
                cv_score REAL
            )
        """)

        existing = con.execute(
            "SELECT experiment_id FROM registry_models"
        ).fetchall()
        known = {row[0] for row in existing}

        experiments = con.execute("""
            SELECT experiment_id, best_model, task, artifact_path,
                   created_at, dataset_name, accuracy, f1_score,
                   r2_score, cv_score
            FROM experiments
            ORDER BY created_at ASC, experiment_id ASC
        """).fetchall()

        versions = {}

        for row in experiments:
            (experiment_id, name, task, artifact, created,
             dataset, accuracy, f1, r2, cv) = row

            key = (name, task)
            versions[key] = versions.get(key, 0) + 1

            if experiment_id in known:
                continue

            con.execute("""
                INSERT INTO registry_models (
                    model_id, experiment_id, model_name, task,
                    version, status, artifact_path, created_at,
                    dataset_name, accuracy, f1_score, r2_score, cv_score
                )
                VALUES (?, ?, ?, ?, ?, 'Staging', ?, ?, ?, ?, ?, ?, ?)
            """, (
                experiment_id, experiment_id, name, task,
                versions[key], artifact, created, dataset,
                accuracy, f1, r2, cv
            ))

        con.commit()


def get_registry_models():
    initialize_registry()

    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query("""
            SELECT model_id, model_name, task, version, status,
                   dataset_name, accuracy, f1_score, r2_score,
                   cv_score, created_at, artifact_path
            FROM registry_models
            ORDER BY created_at DESC
        """, con)


def update_model_status(model_id, new_status):
    if new_status not in REGISTRY_STATUSES:
        raise ValueError("Invalid model status.")

    initialize_registry()

    with sqlite3.connect(DB_PATH) as con:
        row = con.execute("""
            SELECT model_name, task
            FROM registry_models
            WHERE model_id = ?
        """, (model_id,)).fetchone()

        if row is None:
            raise ValueError("Registered model was not found.")

        if new_status == "Production":
            con.execute("""
                UPDATE registry_models
                SET status = 'Staging'
                WHERE model_name = ? AND task = ?
                  AND status = 'Production'
            """, row)

        con.execute("""
            UPDATE registry_models
            SET status = ?
            WHERE model_id = ?
        """, (new_status, model_id))

        con.commit()


def get_registered_model_path(model_id):
    initialize_registry()

    with sqlite3.connect(DB_PATH) as con:
        row = con.execute("""
            SELECT artifact_path
            FROM registry_models
            WHERE model_id = ?
        """, (model_id,)).fetchone()

    if row is None:
        raise ValueError("Registered model was not found.")

    path = (ROOT / row[0]).resolve()

    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("Invalid model artifact location.")

    if not path.is_file():
        raise FileNotFoundError(f"Model artifact missing: {path}")

    return path


def load_registered_model(model_id):
    return joblib.load(get_registered_model_path(model_id))


def get_registered_model_bytes(model_id):
    return get_registered_model_path(model_id).read_bytes()
