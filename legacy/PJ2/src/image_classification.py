"""Train and evaluate the coursework classifiers on image-level features."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from image_datasets import ImageDataset

CLASSIFIERS = ("rbf_svm", "knn", "logreg")


def evaluate_classifier(
    classifier: str,
    features: dict[str, np.ndarray],
    labels: dict[str, list[str]],
    *,
    dataset: ImageDataset,
    feature_parameters: dict,
    feature_label: str,
    feature_seconds: dict[str, float],
    output_dir: Path,
) -> None:
    if classifier == "rbf_svm":
        model = SVC(kernel="rbf", C=1.0, gamma="scale")
        model_parameters = {"kernel": model.kernel, "C": model.C, "gamma": model.gamma}
        model_label = "RBF SVM"
    elif classifier == "knn":
        model = KNeighborsClassifier(n_neighbors=5, metric="euclidean", weights="uniform")
        model_parameters = {
            "n_neighbors": model.n_neighbors,
            "metric": model.metric,
            "weights": model.weights,
        }
        model_label = "KNN (k=5, Euclidean)"
    elif classifier == "logreg":
        model = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1_000)
        model_parameters = {
            "objective": "multinomial",
            "penalty": model.penalty,
            "C": model.C,
            "solver": model.solver,
            "max_iter": model.max_iter,
        }
        model_label = "multinomial logistic regression"
    else:
        raise ValueError(f"Unsupported classifier: {classifier}")

    started = perf_counter()
    model.fit(features["train"], labels["train"])
    predictions = model.predict(features["test"])
    classification_seconds = perf_counter() - started

    class_names = dataset.classes
    matrix = confusion_matrix(labels["test"], predictions, labels=class_names)
    accuracy = accuracy_score(labels["test"], predictions)
    macro_f1 = f1_score(labels["test"], predictions, average="macro")
    metrics = {
        "dataset": dataset.name,
        "train_images": len(labels["train"]),
        "test_images": len(labels["test"]),
        "feature": feature_parameters,
        "classifier": {"name": type(model).__name__, **model_parameters},
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "correct_predictions": int(matrix.trace()),
        "class_order": class_names,
        "per_class_recall": dict(zip(class_names, (matrix.diagonal() / matrix.sum(axis=1)).tolist())),
        "confusion_matrix": matrix.tolist(),
        "seconds": {
            **feature_seconds,
            "fit_and_predict": round(classification_seconds, 3),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    figure_size = (7, 6) if len(class_names) <= 6 else (10, 8)
    figure = Figure(figsize=figure_size, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    display_names = [name.replace("_", " ") for name in class_names]
    display = ConfusionMatrixDisplay(matrix, display_labels=display_names)
    display.plot(ax=axes, cmap="Blues", colorbar=False, values_format="d", xticks_rotation=30)
    axes.set_title(f"{dataset.title}: {feature_label} + {model_label}")
    figure.savefig(output_dir / "confusion_matrix.png", dpi=180)

    print(f"{model_label} accuracy: {accuracy:.2%} ({matrix.trace()}/{len(predictions)})")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Results: {output_dir}", flush=True)
