from pathlib import Path
import time
import csv

import torch
import torch.nn as nn

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Configuration

BASE_PATH = Path(__file__).parent
DATASET_PATH = BASE_PATH / "Split Dataset"
MODELS_PATH = BASE_PATH / "Saved Models"
RESULTS_PATH = BASE_PATH / "Results"

RESULTS_PATH.mkdir(exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 8
NUM_CLASSES = 3

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Image Preprocessing

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load Test Dataset

test_dataset = datasets.ImageFolder(
    DATASET_PATH / "Test",
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=device.type == "cuda"
)

CLASS_NAMES = test_dataset.classes

criterion = nn.CrossEntropyLoss()


# Build and Load Model

def load_model(model_name):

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
        raise ValueError("Unknown Model")

    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    model_path = (
        MODELS_PATH / f"{model_name} Best.pth"
    )

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    assert (
        checkpoint["class_to_idx"]
        == test_dataset.class_to_idx
    ), "Class mapping mismatch!"

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model, checkpoint, model_path


# Evaluate Model

def evaluate_model(model_name):

    print("\n" + "=" * 50)
    print(f"Evaluating {model_name}")
    print("=" * 50)

    model, checkpoint, model_path = load_model(
        model_name
    )

    all_labels = []
    all_predictions = []

    total_loss = 0.0
    inference_time = 0.0

    # GPU Warm-up

    sample = torch.randn(
        BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE
    ).to(device)

    with torch.inference_mode():

        for _ in range(10):
            model(sample)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Testing

    with torch.inference_mode():

        for batch_index, (images, labels) in enumerate(
            test_loader
        ):

            images = images.to(device)
            labels = labels.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()

            start_time = time.perf_counter()

            outputs = model(images)

            if device.type == "cuda":
                torch.cuda.synchronize()

            inference_time += (
                time.perf_counter() - start_time
            )

            loss = criterion(outputs, labels)

            total_loss += (
                loss.item() * images.size(0)
            )

            predictions = outputs.argmax(dim=1)

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            if (batch_index + 1) % 50 == 0:

                print(
                    f"Batch [{batch_index + 1}/"
                    f"{len(test_loader)}]"
                )

    # Calculate Metrics

    test_loss = total_loss / len(test_dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES))
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    average_inference = (
        inference_time / len(test_dataset) * 1000
    )

    model_size = (
        model_path.stat().st_size / (1024 ** 2)
    )

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    # Print Results

    print("\n===== Evaluation Results =====")

    print("Model:", model_name)
    print("Best Epoch:", checkpoint["epoch"])

    print(
        f"Best Validation Accuracy: "
        f"{checkpoint['validation_accuracy']:.2f}%"
    )

    print(f"Test Images: {len(test_dataset)}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro Precision: {precision * 100:.2f}%")
    print(f"Macro Recall: {recall * 100:.2f}%")
    print(f"Macro F1-Score: {f1 * 100:.2f}%")

    print(f"Total Parameters: {total_parameters}")
    print(f"Model Size: {model_size:.2f} MiB")

    print(
        f"Average Inference Time: "
        f"{average_inference:.4f} ms/image"
    )

    print("\n===== Confusion Matrix =====")
    print("Class Order:", CLASS_NAMES)
    print(matrix)

    print("\n===== Classification Report =====")
    print(report)

    # Save Classification Report

    with open(
        RESULTS_PATH / f"{model_name} Report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    # Save Confusion Matrix

    with open(
        RESULTS_PATH / f"{model_name} Confusion Matrix.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            ["Actual / Predicted"] + CLASS_NAMES
        )

        for class_name, row in zip(
            CLASS_NAMES, matrix
        ):

            writer.writerow(
                [class_name] + row.tolist()
            )

    return {
        "Model": model_name,
        "Best Epoch": checkpoint["epoch"],
        "Validation Accuracy": checkpoint[
            "validation_accuracy"
        ],
        "Test Accuracy": accuracy * 100,
        "Test Loss": test_loss,
        "Macro Precision": precision * 100,
        "Macro Recall": recall * 100,
        "Macro F1-Score": f1 * 100,
        "Parameters": total_parameters,
        "Model Size MiB": model_size,
        "Inference Time ms/image": average_inference
    }


# Evaluate Both Models

print("===== Model Evaluation =====\n")

print("Device:", device)
print("Test Images:", len(test_dataset))
print("Classes:", CLASS_NAMES)

resnet_results = evaluate_model("ResNet50")

googlenet_results = evaluate_model("GoogLeNet")

results = [
    resnet_results,
    googlenet_results
]

# Save Final Comparison

with open(
    RESULTS_PATH / "Models Comparison.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

# Final Summary

print("\n===== Final Models Comparison =====\n")

for result in results:

    print(result["Model"])

    print(
        f"Test Accuracy: "
        f"{result['Test Accuracy']:.2f}%"
    )

    print(
        f"Macro F1-Score: "
        f"{result['Macro F1-Score']:.2f}%"
    )

    print("-" * 35)

print("Evaluation Completed Successfully!")
print("All Results Saved Successfully!")