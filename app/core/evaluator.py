import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

from sklearn.preprocessing import label_binarize
from sklearn.inspection import permutation_importance


def evaluate_classification(model, X_test, y_test):
    predictions = model.predict(X_test)

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(y_test, predictions)

    return {
        "predictions": predictions,
        "report": report,
        "confusion_matrix": matrix
    }


def plot_confusion_matrix(matrix, labels):
    fig, ax = plt.subplots(figsize=(7, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    )

    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Model Confusion Matrix")
    fig.tight_layout()

    return fig


def plot_feature_importance(model, X_test, y_test, task):
    scoring = "accuracy" if task == "Classification" else "r2"

    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring=scoring
    )

    importance = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": result.importances_mean
    }).sort_values("Importance", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        ax=ax
    )

    ax.set_title("Permutation Feature Importance")
    fig.tight_layout()

    return fig, importance


def plot_roc_analysis(model, X_test, y_test):
    if not hasattr(model, "predict_proba"):
        raise ValueError("This model does not support probability predictions.")

    classes = model.named_steps["model"].classes_
    probabilities = model.predict_proba(X_test)

    y_binary = label_binarize(y_test, classes=classes)

    if len(classes) == 2:
        y_binary = np.column_stack([
            1 - y_binary[:, 0],
            y_binary[:, 0]
        ])

    fig, ax = plt.subplots(figsize=(8, 6))
    auc_scores = {}

    for index, class_name in enumerate(classes):
        actual = y_binary[:, index]

        if len(np.unique(actual)) < 2:
            continue

        fpr, tpr, _ = roc_curve(actual, probabilities[:, index])
        score = auc(fpr, tpr)

        auc_scores[str(class_name)] = float(score)

        ax.plot(
            fpr,
            tpr,
            label=f"{class_name} (AUC = {score:.3f})"
        )

    ax.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — One-vs-Rest")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    return fig, auc_scores


def plot_precision_recall_analysis(model, X_test, y_test):
    if not hasattr(model, "predict_proba"):
        raise ValueError("This model does not support probability predictions.")

    classes = model.named_steps["model"].classes_
    probabilities = model.predict_proba(X_test)

    y_binary = label_binarize(y_test, classes=classes)

    if len(classes) == 2:
        y_binary = np.column_stack([
            1 - y_binary[:, 0],
            y_binary[:, 0]
        ])

    fig, ax = plt.subplots(figsize=(8, 6))
    scores = {}

    for index, class_name in enumerate(classes):
        actual = y_binary[:, index]

        if actual.sum() == 0:
            continue

        precision, recall, _ = precision_recall_curve(
            actual,
            probabilities[:, index]
        )

        score = average_precision_score(
            actual,
            probabilities[:, index]
        )

        scores[str(class_name)] = float(score)

        ax.plot(
            recall,
            precision,
            label=f"{class_name} (AP = {score:.3f})"
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curve")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    return fig, scores
