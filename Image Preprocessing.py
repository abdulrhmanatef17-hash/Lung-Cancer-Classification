from pathlib import Path
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

BASE_PATH = Path(__file__).parent
DATASET_PATH = BASE_PATH / "Split Dataset"

IMAGE_SIZE = 224
BATCH_SIZE = 8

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

test_dataset = datasets.ImageFolder(
    DATASET_PATH / "Test",
    transform=transform
)

# Create DataLoaders

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Device

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Dataset Information

print("===== Image Preprocessing =====\n")

print("Device:", device)
print("Classes:", train_dataset.classes)
print("Class Mapping:", train_dataset.class_to_idx)

print("\nTraining Images:", len(train_dataset))
print("Validation Images:", len(val_dataset))
print("Testing Images:", len(test_dataset))

print("\nBatch Size:", BATCH_SIZE)
print("Training Batches:", len(train_loader))
print("Validation Batches:", len(val_loader))
print("Testing Batches:", len(test_loader))

# Test One Batch

images, labels = next(iter(train_loader))

print("\n===== Batch Information =====")

print("Images Shape:", images.shape)
print("Labels Shape:", labels.shape)
print("Data Type:", images.dtype)

print("\nPreprocessing Completed Successfully!")