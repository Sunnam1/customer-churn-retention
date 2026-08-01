from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import ARTIFACT_DIR, METRICS_PATH, MODEL_PATH, RANDOM_STATE
from app.data import FEATURES, TARGET, validate_training_frame

NUMERIC = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
CATEGORICAL = [name for name in FEATURES if name not in NUMERIC]


@dataclass
class Metrics:
    model: str
    precision: float
    recall: float
    f1: float
    pr_auc: float
    threshold: float = 0.5


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def candidate_models() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=350,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate(name: str, pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> Metrics:
    probability = pipeline.predict_proba(x_test)[:, 1]
    prediction = probability >= 0.5
    return Metrics(
        model=name,
        precision=float(precision_score(y_test, prediction, zero_division=0)),
        recall=float(recall_score(y_test, prediction, zero_division=0)),
        f1=float(f1_score(y_test, prediction, zero_division=0)),
        pr_auc=float(average_precision_score(y_test, probability)),
    )


def train_and_save(frame: pd.DataFrame) -> tuple[Pipeline, list[Metrics]]:
    clean = validate_training_frame(frame)
    x_train, x_test, y_train, y_test = train_test_split(
        clean[FEATURES],
        clean[TARGET],
        test_size=0.25,
        stratify=clean[TARGET],
        random_state=RANDOM_STATE,
    )
    results: list[tuple[Metrics, Pipeline]] = []
    for name, estimator in candidate_models().items():
        pipeline = Pipeline([("preprocessor", build_preprocessor()), ("classifier", estimator)])
        pipeline.fit(x_train, y_train)
        results.append((evaluate(name, pipeline, x_test, y_test), pipeline))

    best_metrics, best_pipeline = max(results, key=lambda item: item[0].pr_auc)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    payload = {
        "selected_model": best_metrics.model,
        "selection_metric": "pr_auc",
        "holdout_rows": len(x_test),
        "results": [asdict(metrics) for metrics, _ in results],
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return best_pipeline, [metrics for metrics, _ in results]


def explain_prediction(pipeline: Pipeline, row: pd.DataFrame, limit: int = 5) -> list[dict]:
    """Return transparent local contributions for linear models and feature importances otherwise."""
    transformed = pipeline.named_steps["preprocessor"].transform(row)
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "coef_"):
        values = transformed[0] * classifier.coef_[0]
    else:
        values = transformed[0] * classifier.feature_importances_
    order = np.argsort(np.abs(values))[::-1][:limit]
    return [
        {
            "feature": str(names[index]).replace("num__", "").replace("cat__", ""),
            "contribution": round(float(values[index]), 4),
            "direction": "increases risk" if values[index] >= 0 else "decreases risk",
        }
        for index in order
    ]

