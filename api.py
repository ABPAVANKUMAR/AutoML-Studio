from typing import Optional
import math

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.core.model_registry import (
    get_registry_models,
    load_registered_model,
    initialize_registry,
)

app = FastAPI(
    title="AutoML Studio API",
    description="Production machine learning model serving API",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    model_id: Optional[str] = Field(
        default=None,
        description="Registered model ID. Defaults to the latest Production model.",
    )
    features: dict[str, float] = Field(
        ...,
        description="Input feature names and numerical values.",
    )


def get_production_models():
    registry = get_registry_models()

    if registry.empty:
        return registry

    return registry[
        registry["status"].astype(str).str.lower() == "production"
    ].copy()


def get_selected_model(model_id=None):
    production = get_production_models()

    if production.empty:
        raise HTTPException(
            status_code=503,
            detail="No Production model is available. Promote a model in AutoML Studio first.",
        )

    if model_id:
        selected = production[
            production["model_id"].astype(str) == str(model_id)
        ]
        if selected.empty:
            raise HTTPException(
                status_code=404,
                detail="The requested model is not registered as Production.",
            )
    else:
        selected = production.sort_values(
            "created_at", ascending=False
        ).head(1)

    row = selected.iloc[0]

    try:
        model = load_registered_model(str(row["model_id"]))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load the registered model: {exc}",
        )

    return row, model


@app.on_event("startup")
def startup():
    initialize_registry()


@app.get("/")
def home():
    return {
        "message": "Welcome to AutoML Studio API",
        "documentation": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    try:
        production = get_production_models()

        return {
            "status": "healthy",
            "service": "AutoML Studio API",
            "production_models": len(production),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"API health check failed: {exc}",
        )


@app.get("/models")
def list_models():
    registry = get_registry_models()

    if registry.empty:
        return {"total": 0, "models": []}

    columns = [
        "model_id",
        "model_name",
        "task",
        "version",
        "status",
        "dataset_name",
    ]

    available = [col for col in columns if col in registry.columns]

    return {
        "total": len(registry),
        "models": registry[available].to_dict(orient="records"),
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    row, model = get_selected_model(request.model_id)

    required_features = list(model.feature_names_in_)
    supplied_features = request.features

    missing = [
        feature for feature in required_features
        if feature not in supplied_features
    ]

    extra = [
        feature for feature in supplied_features
        if feature not in required_features
    ]

    if missing:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Missing required input features.",
                "missing_features": missing,
                "required_features": required_features,
            },
        )

    if extra:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Unexpected input features.",
                "extra_features": extra,
                "required_features": required_features,
            },
        )

    for feature in required_features:
        value = supplied_features[feature]

        if not math.isfinite(value):
            raise HTTPException(
                status_code=422,
                detail=f"Feature '{feature}' must be a finite number.",
            )

    input_data = pd.DataFrame(
        [[supplied_features[name] for name in required_features]],
        columns=required_features,
    )

    try:
        prediction = model.predict(input_data)[0]

        if hasattr(prediction, "item"):
            prediction = prediction.item()

        result = {
            "model_id": str(row["model_id"]),
            "model_name": str(row["model_name"]),
            "version": int(row["version"]),
            "prediction": prediction,
            "task": str(row["task"]),
        }

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            classes = model.classes_

            probability_map = {
                str(label): float(probability)
                for label, probability in zip(classes, probabilities)
            }

            result["confidence"] = float(max(probabilities))
            result["probabilities"] = probability_map

        return result

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        )
