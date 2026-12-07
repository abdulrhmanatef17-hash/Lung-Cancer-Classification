import time
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import accuracy_score


# ==========================================
# Configuration
# ==========================================

BASE_PATH = Path(__file__).resolve().parent

MODELS_PATH = BASE_PATH / "Saved Models"
RESULTS_PATH = BASE_PATH / "Results"
DATASET_PATH = BASE_PATH / "Split Dataset"

RESULTS_PATH.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 8
IMAGE_SIZE = 224

MODEL_NAMES = [
    "ResNet50",
    "GoogLeNet"
]

CLASS_NAMES = [
    "lung_aca",
    "lung_n",
    "lung_scc"
]

CLASS_MAPPING = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}


# ==========================================
# Image Preprocessing
# ==========================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ==========================================
# Load Test Dataset
# ==========================================

def load_test_dataset():

    dataset = datasets.ImageFolder(
        root=DATASET_PATH / "Test",
        transform=transform
    )

    if dataset.class_to_idx != CLASS_MAPPING:

        raise ValueError(
            "Invalid dataset class mapping."
        )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    return loader


# ==========================================
# Load CNN Model
# ==========================================

def load_cnn(model_name):

    if model_name == "ResNet50":

        model = models.resnet50(
            weights=None
        )

    elif model_name == "GoogLeNet":

        model = models.googlenet(
            weights=None,
            aux_logits=False,
            transform_input=True,
            init_weights=False
        )

    else:

        raise ValueError("Unknown model.")

    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES)
    )

    checkpoint = torch.load(
        MODELS_PATH /
        f"{model_name} Best.pth",
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["class_to_idx"] != CLASS_MAPPING:

        raise ValueError(
            "Checkpoint class mapping mismatch."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    return model


# ==========================================
# Synchronize GPU
# ==========================================

def synchronize():

    if DEVICE.type == "cuda":

        torch.cuda.synchronize()


# ==========================================
# File Size
# ==========================================

def file_size_mib(path):

    return path.stat().st_size / (1024 ** 2)


# ==========================================
# Benchmark CNN + FC
# ==========================================

def benchmark_fc(model, loader):

    model.eval()

    # GPU Warm-up

    dummy = torch.randn(
        BATCH_SIZE,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    with torch.inference_mode():

        for _ in range(10):

            model(dummy)

    synchronize()

    total_time = 0.0

    predictions = []
    actual_labels = []

    with torch.inference_mode():

        for images, labels in loader:

            synchronize()

            start_time = time.perf_counter()

            images = images.to(DEVICE)

            outputs = model(images)

            predicted = torch.argmax(
                outputs,
                dim=1
            )

            predicted = predicted.cpu().numpy()

            synchronize()

            total_time += (
                time.perf_counter() - start_time
            )

            predictions.extend(predicted.tolist())

            actual_labels.extend(labels.tolist())

    average_time = (
        total_time / len(loader.dataset)
    ) * 1000

    accuracy = accuracy_score(
        actual_labels,
        predictions
    ) * 100

    return average_time, accuracy


# ==========================================
# Benchmark CNN + SVM
# ==========================================

def benchmark_svm(
        feature_extractor,
        svm_model,
        loader
):

    feature_extractor.eval()

    if not np.array_equal(
        svm_model.classes_,
        [0, 1, 2]
    ):

        raise ValueError(
            "SVM class mapping mismatch."
        )

    # Warm-up

    dummy = torch.randn(
        BATCH_SIZE,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    with torch.inference_mode():

        for _ in range(10):

            features = feature_extractor(dummy)

            features = features.cpu().numpy()

            svm_model.predict(features)

    synchronize()

    total_time = 0.0

    predictions = []
    actual_labels = []

    with torch.inference_mode():

        for images, labels in loader:

            synchronize()

            start_time = time.perf_counter()

            # Transfer Images to GPU

            images = images.to(DEVICE)

            # CNN Feature Extraction

            features = feature_extractor(
                images
            )

            # Transfer Features to CPU

            features = features.cpu().numpy()

            # SVM Classification

            predicted = svm_model.predict(
                features
            )

            synchronize()

            total_time += (
                time.perf_counter() - start_time
            )

            predictions.extend(predicted.tolist())

            actual_labels.extend(labels.tolist())

    average_time = (
        total_time / len(loader.dataset)
    ) * 1000

    accuracy = accuracy_score(
        actual_labels,
        predictions
    ) * 100

    return average_time, accuracy


# ==========================================
# Load Previous Results
# ==========================================

def load_previous_results():

    cnn_results = pd.read_csv(
        RESULTS_PATH /
        "Models Comparison.csv"
    )

    svm_results = pd.read_csv(
        RESULTS_PATH /
        "SVM Models Comparison.csv"
    )

    svm_training = pd.read_csv(
        RESULTS_PATH /
        "SVM Training Summary.csv"
    )

    return (
        cnn_results,
        svm_results,
        svm_training
    )


# ==========================================
# Calculate CNN Training Time
# ==========================================

def get_cnn_training_time(model_name):

    history = pd.read_csv(
        RESULTS_PATH /
        f"{model_name} History.csv"
    )

    total_seconds = history[
        "Epoch Time"
    ].sum()

    return total_seconds / 60


# ==========================================
# Create Final Comparison
# ==========================================

def create_final_comparison():

    (
        cnn_results,
        svm_results,
        svm_training

    ) = load_previous_results()

    test_loader = load_test_dataset()

    final_results = []

    print(f"\nDevice: {DEVICE}")

    if DEVICE.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print(
        f"Test Images: {len(test_loader.dataset)}"
    )

    # Feature extraction times measured
    # in the previous execution (all splits)

    extraction_times = {

        "ResNet50": 268.07,

        "GoogLeNet": 149.24

    }

    for model_name in MODEL_NAMES:

        print("\n" + "=" * 65)

        print(f"Processing {model_name}")

        print("=" * 65)

        cnn_row = cnn_results.loc[
            cnn_results["Model"] == model_name
        ].iloc[0]

        svm_row = svm_results.loc[
            svm_results["Model"] ==
            f"{model_name} + SVM"
        ].iloc[0]

        svm_train_row = svm_training.loc[
            svm_training["Model"] ==
            f"{model_name} + SVM"
        ].iloc[0]

        # ==================================
        # Load CNN
        # ==================================

        model = load_cnn(model_name)

        cnn_parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        fc_parameters = sum(
            parameter.numel()
            for parameter in model.fc.parameters()
        )

        feature_dimension = model.fc.in_features

        cnn_size = file_size_mib(
            MODELS_PATH /
            f"{model_name} Best.pth"
        )

        cnn_training_time = get_cnn_training_time(
            model_name
        )

        # ==================================
        # Benchmark CNN + FC
        # ==================================

        print(
            f"\nBenchmarking {model_name} + FC..."
        )

        fc_time, fc_accuracy = benchmark_fc(
            model,
            test_loader
        )

        if abs(
            fc_accuracy -
            float(cnn_row["Test Accuracy"])
        ) > 0.02:

            raise ValueError(
                "CNN accuracy does not match "
                "previous evaluation."
            )

        final_results.append({

            "Model":
                f"{model_name} + FC",

            "Approach":
                "Deep Learning",

            "Classifier":
                "Fully Connected",

            "Feature Dimension":
                feature_dimension,

            "Validation Accuracy":
                float(cnn_row[
                    "Validation Accuracy"
                ]),

            "Test Accuracy":
                fc_accuracy,

            "Macro Precision":
                float(cnn_row[
                    "Macro Precision"
                ]),

            "Macro Recall":
                float(cnn_row[
                    "Macro Recall"
                ]),

            "Macro F1-Score":
                float(cnn_row[
                    "Macro F1-Score"
                ]),

            "CNN Parameters":
                cnn_parameters,

            "Trainable FC Parameters":
                fc_parameters,

            "Support Vectors":
                0,

            "CNN Checkpoint Size MiB":
                cnn_size,

            "SVM Size MiB":
                0.0,

            "Total Model Size MiB":
                cnn_size,

            "Classifier Training Time Minutes":
                cnn_training_time,

            "Feature Extraction All Splits Minutes":
                0.0,

            "SVM Training Workflow Minutes":
                0.0,

            "Inference Time ms/image":
                fc_time

        })

        print(
            f"Accuracy: {fc_accuracy:.2f}%"
        )

        print(
            f"Inference Time: {fc_time:.4f} ms/image"
        )

        # ==================================
        # Load SVM
        # ==================================

        svm_path = (
            MODELS_PATH /
            f"{model_name} SVM Best.joblib"
        )

        svm_model = joblib.load(
            svm_path
        )

        svm_size = file_size_mib(
            svm_path
        )

        support_vectors = int(
            np.sum(
                svm_model.named_steps[
                    "svm"
                ].n_support_
            )
        )

        # Remove FC Layer

        model.fc = nn.Identity()

        backbone_parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        # ==================================
        # Benchmark CNN + SVM
        # ==================================

        print(
            f"\nBenchmarking {model_name} + SVM..."
        )

        svm_time, svm_accuracy = benchmark_svm(
            model,
            svm_model,
            test_loader
        )

        if abs(
            svm_accuracy -
            float(svm_row["Test Accuracy"])
        ) > 0.02:

            raise ValueError(
                "SVM accuracy does not match "
                "previous evaluation."
            )

        final_svm_training_time = float(
            svm_train_row[
                "Final Training Time Seconds"
            ]
        ) / 60

        svm_workflow_time = float(
            svm_train_row[
                "Total Execution Time Seconds"
            ]
        ) / 60

        extraction_time = (
            extraction_times[model_name] / 60
        )

        final_results.append({

            "Model":
                f"{model_name} + SVM",

            "Approach":
                "Deep Learning + Machine Learning",

            "Classifier":
                "SVM",

            "Feature Dimension":
                feature_dimension,

            "Validation Accuracy":
                float(svm_train_row[
                    "Validation Accuracy"
                ]),

            "Test Accuracy":
                svm_accuracy,

            "Macro Precision":
                float(svm_row[
                    "Macro Precision"
                ]),

            "Macro Recall":
                float(svm_row[
                    "Macro Recall"
                ]),

            "Macro F1-Score":
                float(svm_row[
                    "Macro F1-Score"
                ]),

            "CNN Parameters":
                backbone_parameters,

            "Trainable FC Parameters":
                0,

            "Support Vectors":
                support_vectors,

            "CNN Checkpoint Size MiB":
                cnn_size,

            "SVM Size MiB":
                svm_size,

            "Total Model Size MiB":
                cnn_size + svm_size,

            "Classifier Training Time Minutes":
                final_svm_training_time,

            "Feature Extraction All Splits Minutes":
                extraction_time,

            "SVM Training Workflow Minutes":
                svm_workflow_time,

            "Inference Time ms/image":
                svm_time

        })

        print(
            f"Accuracy: {svm_accuracy:.2f}%"
        )

        print(
            f"Inference Time: {svm_time:.4f} ms/image"
        )

        del model
        del svm_model

        if DEVICE.type == "cuda":

            torch.cuda.empty_cache()

    return pd.DataFrame(
        final_results
    )


# ==========================================
# Save Final Comparison
# ==========================================

def save_results(results):

    output_path = (
        RESULTS_PATH /
        "Final Models Comparison.csv"
    )

    results.to_csv(
        output_path,
        index=False,
        float_format="%.4f"
    )

    print(f"\nComparison Saved: {output_path}")


# ==========================================
# Generate Final Report
# ==========================================

def generate_report(results):

    best_accuracy = results.loc[
        results["Test Accuracy"].idxmax()
    ]

    best_f1 = results.loc[
        results["Macro F1-Score"].idxmax()
    ]

    fastest_model = results.loc[
        results[
            "Inference Time ms/image"
        ].idxmin()
    ]

    smallest_model = results.loc[
        results[
            "Total Model Size MiB"
        ].idxmin()
    ]

    report_path = (
        RESULTS_PATH /
        "Final Comparison Report.txt"
    )

    lines = [

        "=" * 70,

        "LUNG CANCER CLASSIFICATION",

        "FINAL COMPARATIVE ANALYSIS",

        "=" * 70,

        "\nDataset: LC25000 Lung Images",

        "Total Images: 14195",

        "Training Images: 9912",

        "Validation Images: 2130",

        "Test Images: 2153",

        "Number of Classes: 3",

        "\n===== MODEL RESULTS =====\n"

    ]

    for _, row in results.iterrows():

        lines.extend([

            f"Model: {row['Model']}",

            f"Approach: {row['Approach']}",

            f"Classifier: {row['Classifier']}",

            f"Test Accuracy: "
            f"{row['Test Accuracy']:.2f}%",

            f"Macro Precision: "
            f"{row['Macro Precision']:.2f}%",

            f"Macro Recall: "
            f"{row['Macro Recall']:.2f}%",

            f"Macro F1-Score: "
            f"{row['Macro F1-Score']:.2f}%",

            f"Total Model Size: "
            f"{row['Total Model Size MiB']:.2f} MiB",

            f"Classifier Training Time: "
            f"{row['Classifier Training Time Minutes']:.2f} min",

            f"Inference Time: "
            f"{row['Inference Time ms/image']:.4f} ms/image",

            "-" * 70

        ])

    lines.extend([

        "\n===== BEST PERFORMANCE =====",

        f"\nHighest Accuracy: "
        f"{best_accuracy['Model']}",

        f"Accuracy: "
        f"{best_accuracy['Test Accuracy']:.2f}%",

        f"\nHighest F1-Score: "
        f"{best_f1['Model']}",

        f"F1-Score: "
        f"{best_f1['Macro F1-Score']:.2f}%",

        f"\nFastest Model: "
        f"{fastest_model['Model']}",

        f"Inference Time: "
        f"{fastest_model['Inference Time ms/image']:.4f} ms/image",

        f"\nSmallest Model: "
        f"{smallest_model['Model']}",

        f"Model Size: "
        f"{smallest_model['Total Model Size MiB']:.2f} MiB",

        "\n===== METHODOLOGY =====",

        "CNN backbones are frozen.",

        "SVM hyperparameters were selected "
        "using validation data.",

        "All models were evaluated on the "
        "same test dataset.",

        "Inference timing includes tensor "
        "transfer and classification.",

        "SVM inference includes CNN feature "
        "extraction and CPU classification.",

        "Timing excludes image loading, "
        "preprocessing and Grad-CAM.",

        "Model size represents actual stored "
        "checkpoint and classifier files.",

        "SVM feature extraction time includes "
        "all dataset splits.",

        "SVM workflow time includes "
        "hyperparameter selection and final training.",

        "Classifier training times and total "
        "workflow times are distinct measurements.",

        "Patient-independent evaluation "
        "has not been established.",

        "\nFor academic research only."

    ])

    report = "\n".join(lines)

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + report)

    print(f"\nReport Saved: {report_path}")


# ==========================================
# Main Program
# ==========================================

def main():

    start_time = time.perf_counter()

    print("=" * 70)

    print("LUNG CANCER AI")

    print("FINAL MODELS COMPARISON")

    print("=" * 70)

    results = create_final_comparison()

    save_results(results)

    generate_report(results)

    display_columns = [

        "Model",

        "Test Accuracy",

        "Macro Precision",

        "Macro Recall",

        "Macro F1-Score",

        "Total Model Size MiB",

        "Inference Time ms/image"

    ]

    print("\n===== FINAL COMPARISON TABLE =====\n")

    print(
        results[display_columns].round(4).to_string(
            index=False
        )
    )

    elapsed_time = (
        time.perf_counter() - start_time
    ) / 60

    print("\n" + "=" * 70)

    print("Final Comparison Completed Successfully!")

    print(
        f"Total Execution Time: {elapsed_time:.2f} minutes"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()