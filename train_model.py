import argparse
import csv
import json
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from schema import FEATURE_COLUMNS, GENDER_INDEX, NUMERIC_INDICES, TARGET_NAME


def load_dataset(path):
    features = []
    labels = []

    with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        for line_number, row in enumerate(csv.reader(csv_file), start=1):
            if len(row) != 11:
                raise ValueError(
                    f"Expected 11 columns on row {line_number}, found {len(row)}."
                )

            values = {}
            for index, column in enumerate(FEATURE_COLUMNS):
                value = row[index].strip()
                if column == "gender":
                    values[column] = value or None
                else:
                    values[column] = float(value) if value else None

            label = int(row[10].strip())
            if label not in (1, 2):
                raise ValueError(
                    f"Unexpected selector value {label} on row {line_number}; expected 1 or 2."
                )

            features.append([values[column] for column in FEATURE_COLUMNS])
            labels.append(label)

    if not features:
        raise ValueError(f"No data rows found in {path}.")

    return features, labels


def build_pipeline(classifier):
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_INDICES,
            ),
            (
                "gender",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                [GENDER_INDEX],
            ),
        ]
    )
    return Pipeline(
        steps=[("preprocessing", preprocessing), ("classifier", classifier)]
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate an Indian Liver Patient Dataset classifier."
    )
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Path to the headerless ILPD CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "artifacts",
        help="Directory for the trained model and evaluation report.",
    )
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"Dataset file does not exist: {args.data}")

    features, labels = load_dataset(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    candidates = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }
    cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}

    for name, classifier in candidates.items():
        scores = cross_val_score(
            build_pipeline(classifier),
            X_train,
            y_train,
            cv=cross_validation,
            scoring="roc_auc",
        )
        cv_results[name] = {
            "mean_roc_auc": float(scores.mean()),
            "std_roc_auc": float(scores.std()),
            "fold_scores": [float(score) for score in scores],
        }

    selected_name = max(
        cv_results, key=lambda name: cv_results[name]["mean_roc_auc"]
    )
    selected_pipeline = build_pipeline(candidates[selected_name])
    selected_pipeline.fit(X_train, y_train)

    predictions = selected_pipeline.predict(X_test)
    probabilities = selected_pipeline.predict_proba(X_test)[:, 0]
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_liver_patient": float(
            precision_score(y_test, predictions, pos_label=1, zero_division=0)
        ),
        "recall_liver_patient": float(
            recall_score(y_test, predictions, pos_label=1, zero_division=0)
        ),
        "f1_liver_patient": float(
            f1_score(y_test, predictions, pos_label=1, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score([label == 1 for label in y_test], probabilities)),
        "confusion_matrix_labels_1_then_2": confusion_matrix(
            y_test, predictions, labels=[1, 2]
        ).tolist(),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "ilpd_classifier.joblib"
    report_path = args.output_dir / "evaluation.json"

    final_model = build_pipeline(candidates[selected_name])
    final_model.fit(features, labels)
    joblib.dump(
        {
            "model": final_model,
            "feature_columns": FEATURE_COLUMNS,
            "target_name": TARGET_NAME,
            "target_labels": {
                1: "liver patient",
                2: "not liver patient",
            },
        },
        model_path,
    )

    report = {
        "dataset": args.data.name,
        "rows": len(features),
        "class_counts": {
            "1_liver_patient": labels.count(1),
            "2_not_liver_patient": labels.count(2),
        },
        "selected_model": selected_name,
        "selection_metric": "mean 5-fold stratified ROC-AUC on training split",
        "cross_validation": cv_results,
        "holdout": {
            "test_rows": len(y_test),
            "metrics": metrics,
        },
        "saved_model": str(model_path.resolve()),
        "warning": (
            "Research/educational use only. This small, imbalanced dataset and "
            "holdout evaluation are not clinical validation; do not use for diagnosis."
        ),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
