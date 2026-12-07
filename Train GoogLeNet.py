from pathlib import Path
import csv
import time
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# Configuration

BASE_PATH = Path(__file__).parent
DATASET_PATH = BASE_PATH / "Split Dataset"
MODELS_PATH = BASE_PATH / "Saved Models"
RESULTS_PATH = BASE_PATH / "Results"

MODELS_PATH.mkdir(exist_ok=True)
RESULTS_PATH.mkdir(exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 8
NUM_CLASSES = 3
EPOCHS = 20
LEARNING_RATE = 0.0001
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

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

# Load Datasets

train_dataset = datasets.ImageFolder(
    DATASET_PATH / "Train",
    transform=transform
)

val_dataset = datasets.ImageFolder(
    DATASET_PATH / "Validation",
    transform=transform
)

assert train_dataset.class_to_idx == val_dataset.class_to_idx

# DataLoaders

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=device.type == "cuda",
    generator=torch.Generator().manual_seed(SEED)
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=device.type == "cuda"
)

# Build GoogLeNet

model = models.googlenet(
    weights=models.GoogLeNet_Weights.DEFAULT,
    aux_logits=True
)

# Disable Auxiliary Classifiers

model.aux_logits = False
model.aux1 = None
model.aux2 = None

# Freeze Pre-trained Parameters

for param in model.parameters():
    param.requires_grad = False

# Replace Classification Layer

model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)

model = model.to(device)

# Loss Function

criterion = nn.CrossEntropyLoss()

# Optimizer

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=LEARNING_RATE
)

# Training Information

print("===== GoogLeNet Training =====\n")

print("Device:", device)
print("Epochs:", EPOCHS)
print("Batch Size:", BATCH_SIZE)
print("Learning Rate:", LEARNING_RATE)
print("Training Images:", len(train_dataset))
print("Validation Images:", len(val_dataset))
print("Classes:", train_dataset.classes)
print("Auxiliary Classifiers: Disabled")

best_accuracy = -1.0
training_start = time.time()

history = []

# Training Loop

for epoch in range(EPOCHS):

    epoch_start = time.time()

    # Keep Frozen Backbone in Evaluation Mode

    model.eval()
    model.fc.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for batch_index, (images, labels) in enumerate(
        train_loader
    ):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # Forward Propagation

        outputs = model(images)

        # Calculate Loss

        loss = criterion(outputs, labels)

        # Backward Propagation

        loss.backward()

        # Update Weights

        optimizer.step()

        # Training Metrics

        train_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        train_correct += (
            predictions == labels
        ).sum().item()

        train_total += labels.size(0)

        # Batch Progress

        if (batch_index + 1) % 100 == 0:

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Batch [{batch_index + 1}/"
                f"{len(train_loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    train_loss /= train_total

    train_accuracy = (
        100 * train_correct / train_total
    )

    # Validation

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += labels.size(0)

    val_loss /= val_total

    val_accuracy = (
        100 * val_correct / val_total
    )

    epoch_time = time.time() - epoch_start

    # Print Epoch Results

    print("\n" + "=" * 45)

    print(f"Epoch: {epoch + 1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")
    print(f"Epoch Time: {epoch_time:.2f} seconds")

    # Save Best Model

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_to_idx": train_dataset.class_to_idx,
                "epoch": epoch + 1,
                "validation_accuracy": val_accuracy
            },
            MODELS_PATH / "GoogLeNet Best.pth"
        )

        print("Best Model Saved!")

    # Store Training History

    history.append([
        epoch + 1,
        train_loss,
        train_accuracy,
        val_loss,
        val_accuracy,
        epoch_time
    ])

    # Save CSV After Each Epoch

    with open(
        RESULTS_PATH / "GoogLeNet History.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Epoch",
            "Train Loss",
            "Train Accuracy",
            "Validation Loss",
            "Validation Accuracy",
            "Epoch Time"
        ])

        writer.writerows(history)

    print("=" * 45 + "\n")

# Final Results

total_time = time.time() - training_start

print("\n===== Training Completed =====")

print(
    f"Best Validation Accuracy: "
    f"{best_accuracy:.2f}%"
)

print(
    f"Total Training Time: "
    f"{total_time / 60:.2f} minutes"
)

print("Model Saved Successfully!")
print("Training History Saved Successfully!")