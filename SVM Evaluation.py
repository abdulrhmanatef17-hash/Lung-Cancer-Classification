import time
import csv
from pathlib import Path

import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# Configuration
# ==========================================

BASE_PATH = Path(__file__).resolve().parent

FEATURES_PATH = BASE_PATH / "Extracted Features"
MODELS_PATH = BASE_PATH / "Saved Models"
RESULTS_PATH = BASE_PATH / "Results"

RESULTS_PATH.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = [
    "ResNet50",
    "GoogLeNet"
]

CLASS_NAMES = [
    "lung_aca",
    "lung_n",
    "lung_scc"
]

CLASS_LABELS = [0, 1, 2]


# ==========================================
# Load Test Features
# ==========================================

def load_test_features(model_name):

    folder = FEATURES_PATH / model_name

    X_test = np.load(
        folder / "Test Features.npy"
    )

    y_test = np.load(
        folder / "Test Labels.npy"
    )

    expected_size = (
        2048 if model_name == "ResNet50"
        else 1024
    )

    if X_test.shape != (
        len(y_test),
        expected_size
    ):
        raise ValueError(
            "Invalid feature dimensions."
        )

    if not np.isfinite(X_test).all():
        raise ValueError(
            "Invalid feature values."
        )

    if not np.array_equal(
        np.unique(y_test),
        CLASS_LABELS
    ):
        raise ValueError(
            "Invalid class labels."
        )

    return X_test, y_test


# ==========================================
# Evaluate SVM
# ==========================================

def evaluate_svm(model_name):

    print("\n" + "=" * 60)
    print(f"Evaluating {model_name} + SVM")
    print("=" * 60)

    X_test, y_test = load_test_features(
        model_name
    )

    model_path = (
        MODELS_PATH /
        f"{model_name} SVM Best.joblib"
    )

    model = joblib.load(model_path)

    print(f"\nTest Features: {X_test.shape}")
    print(f"Test Labels: {y_test.shape}")

    if not np.array_equal(
        model.classes_,
        CLASS_LABELS
    ):
        raise ValueError(
            "Model class mapping mismatch."
        )

    # Warm-up

    model.predict(X_test[:8])

    # ======================================
    # Prediction and Inference Time
    # ======================================

    start_time = time.perf_counter()

    predictions = model.predict(X_test)

    total_inference_time = (
        time.perf_counter() - start_time
    )

    inference_time = (
        total_inference_time /
        len(X_test)
    ) * 1000

    # ======================================
    # Performance Metrics
    # ======================================

    accuracy = accuracy_score(
        y_test,
        predictions
    ) * 100

    precision = precision_score(
        y_test,
        predictions,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    ) * 100

    recall = recall_score(
        y_test,
        predictions,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    ) * 100

    f1 = f1_score(
        y_test,
        predictions,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    ) * 100

    correct_predictions = int(
        np.sum(predictions == y_test)
    )

    incorrect_predictions = (
        len(y_test) - correct_predictions
    )

    # ======================================
    # Confusion Matrix
    # ======================================

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_LABELS
    )

    # ======================================
    # Classification Report
    # ======================================

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    # ======================================
    # Model Information
    # ======================================

    svm = model.named_steps["svm"]

    support_vectors = int(
        np.sum(svm.n_support_)
    )

    model_size = (
        model_path.stat().st_size /
        (1024 ** 2)
    )

    # ======================================
    # Print Results
    # ======================================

    print("\n===== Evaluation Results =====")

    print(f"Model: {model_name} + SVM")
    print(f"Kernel: {svm.kernel}")
    print(f"C: {svm.C}")
    print(f"Gamma: {svm.gamma}")

    print(f"\nTest Images: {len(y_test)}")

    print(
        f"Correct Predictions: "
        f"{correct_predictions}"
    )

    print(
        f"Incorrect Predictions: "
        f"{incorrect_predictions}"
    )

    print(f"\nTest Accuracy: {accuracy:.2f}%")
    print(f"Macro Precision: {precision:.2f}%")
    print(f"Macro Recall: {recall:.2f}%")
    print(f"Macro F1-Score: {f1:.2f}%")

    print(f"\nSupport Vectors: {support_vectors}")

    print(
        f"SVM Model Size: "
        f"{model_size:.2f} MiB"
    )

    print(
        f"SVM Inference Time: "
        f"{inference_time:.4f} ms/image"
    )

    print("\n===== Confusion Matrix =====")

    print(matrix)

    print("\n===== Classification Report =====")

    print(report)

    # ======================================
    # Save Confusion Matrix
    # ======================================

    matrix_file = (
        RESULTS_PATH /
        f"{model_name} SVM Confusion Matrix.csv"
    )

    with open(
        matrix_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            ["Actual / Predicted"] + CLASS_NAMES
        )

        for index, row in enumerate(matrix):

            writer.writerow(
                [CLASS_NAMES[index]] + row.tolist()
            )

    # ======================================
    # Save Evaluation Report
    # ======================================

    report_file = (
        RESULTS_PATH /
        f"{model_name} SVM Report.txt"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            f"Model: {model_name} + SVM\n"
        )

        file.write(f"Kernel: {svm.kernel}\n")
        file.write(f"C: {svm.C}\n")
        file.write(f"Gamma: {svm.gamma}\n")

        file.write(
            f"Test Images: {len(y_test)}\n"
        )

        file.write(
            f"Correct Predictions: "
            f"{correct_predictions}\n"
        )

        file.write(
            f"Incorrect Predictions: "
            f"{incorrect_predictions}\n"
        )

        file.write(
            f"\nAccuracy: {accuracy:.2f}%\n"
        )

        file.write(
            f"Macro Precision: {precision:.2f}%\n"
        )

        file.write(
            f"Macro Recall: {recall:.2f}%\n"
        )

        file.write(
            f"Macro F1-Score: {f1:.2f}%\n"
        )

        file.write(
            f"Support Vectors: {support_vectors}\n"
        )

        file.write(
            f"SVM Model Size: {model_size:.2f} MiB\n"
        )

        file.write(
            f"SVM Inference Time: "
            f"{inference_time:.4f} ms/image\n"
        )

        file.write(
            "\nTiming excludes CNN feature extraction.\n"
        )

        file.write("\nConfusion Matrix:\n")
        file.write(str(matrix))

        file.write("\n\nClassification Report:\n")
        file.write(report)

    print(f"\nReport Saved: {report_file}")

    print(
        f"Confusion Matrix Saved: {matrix_file}"
    )

    return {
        "Model": f"{model_name} + SVM",
        "Test Images": len(y_test),
        "Test Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1-Score": f1,
        "Correct Predictions": correct_predictions,
        "Incorrect Predictions": incorrect_predictions,
        "Support Vectors": support_vectors,
        "SVM Model Size MiB": model_size,
        "SVM Inference Time ms/image": inference_time
    }


# ==========================================
# Save Comparison
# ==========================================

def save_comparison(results):

    comparison_file = (
        RESULTS_PATH /
        "SVM Models Comparison.csv"
    )

    with open(
        comparison_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print(
        f"\nComparison Saved: {comparison_file}"
    )


# ==========================================
# Main Program
# ==========================================

def main():

    start_time = time.perf_counter()

    print("=" * 60)
    print("CNN Features + SVM Evaluation")
    print("=" * 60)

    results = []

    for model_name in MODEL_NAMES:

        result = evaluate_svm(model_name)

        results.append(result)

    save_comparison(results)

    print("\n" + "=" * 60)
    print("Final SVM Models Comparison")
    print("=" * 60)

    for result in results:

        print(f"\nModel: {result['Model']}")

        print(
            f"Accuracy: "
            f"{result['Test Accuracy']:.2f}%"
        )

        print(
            f"Precision: "
            f"{result['Macro Precision']:.2f}%"
        )

        print(
            f"Recall: "
            f"{result['Macro Recall']:.2f}%"
        )

        print(
            f"F1-Score: "
            f"{result['Macro F1-Score']:.2f}%"
        )

    best_model = max(
        results,
        key=lambda result: result["Test Accuracy"]
    )

    print(
        f"\nHighest Test Accuracy: "
        f"{best_model['Model']}"
    )

    total_time = (
        time.perf_counter() - start_time
    )

    print(
        f"Total Evaluation Time: "
        f"{total_time:.2f} seconds"
    )

    print("\nSVM Evaluation Completed Successfully!")


if __name__ == "__main__":

    main()