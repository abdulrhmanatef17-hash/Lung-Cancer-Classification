import time
import csv
from pathlib import Path

import numpy as np
import joblib

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score


# ==========================================
# Configuration
# ==========================================

BASE_PATH = Path(__file__).resolve().parent

FEATURES_PATH = BASE_PATH / "Extracted Features"
MODELS_PATH = BASE_PATH / "Saved Models"
RESULTS_PATH = BASE_PATH / "Results"

MODELS_PATH.mkdir(parents=True, exist_ok=True)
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

RANDOM_STATE = 42

C_VALUES = [0.1, 1, 10]

GAMMA_VALUES = ["scale", 0.001]


# ==========================================
# Load Extracted Features
# ==========================================

def load_features(model_name, split_name):

    model_folder = FEATURES_PATH / model_name

    features = np.load(
        model_folder /
        f"{split_name} Features.npy"
    )

    labels = np.load(
        model_folder /
        f"{split_name} Labels.npy"
    )

    if len(features) != len(labels):

        raise ValueError(
            "Features and labels count mismatch."
        )

    if not np.isfinite(features).all():

        raise ValueError(
            "Invalid values in features."
        )

    expected_size = (
        2048 if model_name == "ResNet50"
        else 1024
    )

    if features.ndim != 2 or features.shape[1] != expected_size:

        raise ValueError(
            "Invalid feature dimensions."
        )

    if not np.array_equal(
        np.unique(labels),
        np.array([0, 1, 2])
    ):

        raise ValueError(
            "Invalid class labels."
        )

    return features, labels


# ==========================================
# Create SVM Pipeline
# ==========================================

def create_svm(c_value, gamma_value):

    pipeline = Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "svm",
            SVC(
                kernel="rbf",
                C=c_value,
                gamma=gamma_value,
                probability=False,
                cache_size=512,
                random_state=RANDOM_STATE
            )
        )

    ])

    return pipeline


# ==========================================
# Train SVM
# ==========================================

def train_svm(model_name):

    print("\n" + "=" * 60)
    print(f"Training {model_name} + SVM")
    print("=" * 60)

    model_start = time.perf_counter()

    # Load Training and Validation Data

    X_train, y_train = load_features(
        model_name,
        "Train"
    )

    X_val, y_val = load_features(
        model_name,
        "Validation"
    )

    print(f"\nTraining Features: {X_train.shape}")
    print(f"Training Labels: {y_train.shape}")

    print(f"Validation Features: {X_val.shape}")
    print(f"Validation Labels: {y_val.shape}")

    best_accuracy = -1.0
    best_f1 = -1.0

    best_c = None
    best_gamma = None
    best_training_time = None

    history = []

    experiment_number = 0

    total_experiments = (
        len(C_VALUES) * len(GAMMA_VALUES)
    )

    # ======================================
    # Hyperparameter Selection
    # ======================================

    for c_value in C_VALUES:

        for gamma_value in GAMMA_VALUES:

            experiment_number += 1

            print("\n" + "-" * 60)

            print(
                f"Experiment "
                f"[{experiment_number}/{total_experiments}]"
            )

            print(f"Kernel: RBF")
            print(f"C: {c_value}")
            print(f"Gamma: {gamma_value}")

            svm = create_svm(
                c_value,
                gamma_value
            )

            # Train on Training Dataset Only

            start_time = time.perf_counter()

            svm.fit(
                X_train,
                y_train
            )

            training_time = (
                time.perf_counter() - start_time
            )

            # Evaluate on Validation Dataset

            val_predictions = svm.predict(
                X_val
            )

            val_accuracy = accuracy_score(
                y_val,
                val_predictions
            ) * 100

            val_f1 = f1_score(
                y_val,
                val_predictions,
                average="macro",
                zero_division=0
            ) * 100

            print(
                f"Validation Accuracy: "
                f"{val_accuracy:.2f}%"
            )

            print(
                f"Validation F1-Score: "
                f"{val_f1:.2f}%"
            )

            print(
                f"Training Time: "
                f"{training_time:.2f} seconds"
            )

            history.append([
                experiment_number,
                "RBF",
                c_value,
                gamma_value,
                val_accuracy,
                val_f1,
                training_time
            ])

            # Select Best Hyperparameters

            if (
                val_accuracy > best_accuracy
                or (
                    val_accuracy == best_accuracy
                    and val_f1 > best_f1
                )
            ):

                best_accuracy = val_accuracy
                best_f1 = val_f1

                best_c = c_value
                best_gamma = gamma_value

                best_training_time = training_time

                print("New Best Configuration!")

    # ======================================
    # Train Final SVM
    # ======================================

    print("\n" + "=" * 60)
    print("Training Final SVM")
    print("=" * 60)

    print(f"Best C: {best_c}")
    print(f"Best Gamma: {best_gamma}")

    # Enable probability estimates for UI

    best_model = Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "svm",
            SVC(
                kernel="rbf",
                C=best_c,
                gamma=best_gamma,
                probability=True,
                cache_size=512,
                random_state=RANDOM_STATE
            )
        )

    ])

    final_start = time.perf_counter()

    best_model.fit(
        X_train,
        y_train
    )

    final_training_time = (
        time.perf_counter() - final_start
    )

    # ======================================
    # Final Training and Validation Metrics
    # ======================================

    train_predictions = best_model.predict(
        X_train
    )

    val_predictions = best_model.predict(
        X_val
    )

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    ) * 100

    final_val_accuracy = accuracy_score(
        y_val,
        val_predictions
    ) * 100

    final_val_f1 = f1_score(
        y_val,
        val_predictions,
        average="macro",
        zero_division=0
    ) * 100

    support_vectors = int(
        np.sum(
            best_model.named_steps["svm"].n_support_
        )
    )

    # ======================================
    # Save Trained Model
    # ======================================

    model_file = (
        MODELS_PATH /
        f"{model_name} SVM Best.joblib"
    )

    joblib.dump(
        best_model,
        model_file
    )

    model_size = (
        model_file.stat().st_size /
        (1024 ** 2)
    )

    # ======================================
    # Save Training History
    # ======================================

    history_file = (
        RESULTS_PATH /
        f"{model_name} SVM History.csv"
    )

    with open(
        history_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Experiment",
            "Kernel",
            "C",
            "Gamma",
            "Validation Accuracy",
            "Validation F1-Score",
            "Training Time Seconds"
        ])

        writer.writerows(history)

    total_time = (
        time.perf_counter() - model_start
    )

    # ======================================
    # Print Final Results
    # ======================================

    print("\n" + "=" * 60)
    print("Final SVM Training Results")
    print("=" * 60)

    print(f"Model: {model_name} + SVM")
    print(f"Kernel: RBF")
    print(f"Best C: {best_c}")
    print(f"Best Gamma: {best_gamma}")

    print(
        f"Training Accuracy: "
        f"{train_accuracy:.2f}%"
    )

    print(
        f"Validation Accuracy: "
        f"{final_val_accuracy:.2f}%"
    )

    print(
        f"Validation F1-Score: "
        f"{final_val_f1:.2f}%"
    )

    print(
        f"Support Vectors: {support_vectors}"
    )

    print(
        f"Final Training Time: "
        f"{final_training_time:.2f} seconds"
    )

    print(
        f"Total Execution Time: "
        f"{total_time / 60:.2f} minutes"
    )

    print(
        f"Model Size: {model_size:.2f} MiB"
    )

    print(f"\nModel Saved: {model_file}")
    print(f"History Saved: {history_file}")

    return {
        "Model": f"{model_name} + SVM",
        "Kernel": "RBF",
        "Best C": best_c,
        "Best Gamma": best_gamma,
        "Training Accuracy": train_accuracy,
        "Validation Accuracy": final_val_accuracy,
        "Validation F1-Score": final_val_f1,
        "Support Vectors": support_vectors,
        "Selection Fit Time Seconds": best_training_time,
        "Final Training Time Seconds": final_training_time,
        "Total Execution Time Seconds": total_time,
        "Model Size MiB": model_size
    }


# ==========================================
# Save Training Summary
# ==========================================

def save_summary(results):

    summary_file = (
        RESULTS_PATH /
        "SVM Training Summary.csv"
    )

    with open(
        summary_file,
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

    print(f"\nSummary Saved: {summary_file}")


# ==========================================
# Main Program
# ==========================================

def main():

    total_start = time.perf_counter()

    print("=" * 60)
    print("CNN Features + SVM Training")
    print("=" * 60)

    print("\nDevice: CPU")
    print("Classifier: Support Vector Machine")
    print("Kernel: RBF")
    print("Feature Scaling: StandardScaler")

    print("\nHyperparameters:")

    print(f"C Values: {C_VALUES}")
    print(f"Gamma Values: {GAMMA_VALUES}")

    results = []

    for model_name in MODEL_NAMES:

        result = train_svm(model_name)

        results.append(result)

    save_summary(results)

    # Final Comparison

    print("\n" + "=" * 60)
    print("Final SVM Training Comparison")
    print("=" * 60)

    for result in results:

        print(f"\nModel: {result['Model']}")

        print(
            f"Training Accuracy: "
            f"{result['Training Accuracy']:.2f}%"
        )

        print(
            f"Validation Accuracy: "
            f"{result['Validation Accuracy']:.2f}%"
        )

        print(
            f"Validation F1-Score: "
            f"{result['Validation F1-Score']:.2f}%"
        )

        print(
            f"Best C: {result['Best C']}"
        )

        print(
            f"Best Gamma: {result['Best Gamma']}"
        )

        print("-" * 60)

    total_time = (
        time.perf_counter() - total_start
    ) / 60

    print("\nSVM Training Completed Successfully!")

    print(
        f"Total Time: {total_time:.2f} minutes"
    )

    print("=" * 60)


if __name__ == "__main__":

    main()