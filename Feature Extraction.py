import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader


# ==========================================
# Configuration
# ==========================================

BASE_PATH = Path(__file__).resolve().parent

DATASET_PATH = BASE_PATH / "Split Dataset"
MODELS_PATH = BASE_PATH / "Saved Models"
FEATURES_PATH = BASE_PATH / "Extracted Features"

FEATURES_PATH.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = [
    "lung_aca",
    "lung_n",
    "lung_scc"
]


# ==========================================
# Image Preprocessing
# ==========================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# Load Datasets
# ==========================================

def load_datasets():

    loaders = {}

    for split in ["Train", "Validation", "Test"]:

        dataset = datasets.ImageFolder(
            root=DATASET_PATH / split,
            transform=transform
        )

        expected_mapping = {
            name: index
            for index, name in enumerate(CLASS_NAMES)
        }

        if dataset.class_to_idx != expected_mapping:
            raise ValueError(
                f"Invalid class mapping in {split}"
            )

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=DEVICE.type == "cuda"
        )

        loaders[split] = loader

        print(
            f"{split} Images: {len(dataset)}"
        )

    return loaders


# ==========================================
# Load ResNet50
# ==========================================

def load_resnet50():

    model = models.resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        3
    )

    checkpoint = torch.load(
        MODELS_PATH / "ResNet50 Best.pth",
        map_location="cpu",
        weights_only=True
    )

    validate_checkpoint(checkpoint)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Remove Classification Head

    model.fc = nn.Identity()

    model = model.to(DEVICE)

    model.eval()

    print("ResNet50 Loaded Successfully!")
    print("Feature Vector Size: 2048")

    return model


# ==========================================
# Load GoogLeNet
# ==========================================

def load_googlenet():

    model = models.googlenet(
        weights=None,
        aux_logits=False,
        transform_input=True,
        init_weights=False
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        3
    )

    checkpoint = torch.load(
        MODELS_PATH / "GoogLeNet Best.pth",
        map_location="cpu",
        weights_only=True
    )

    validate_checkpoint(checkpoint)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Remove Classification Head

    model.fc = nn.Identity()

    model = model.to(DEVICE)

    model.eval()

    print("GoogLeNet Loaded Successfully!")
    print("Feature Vector Size: 1024")

    return model


# ==========================================
# Validate Checkpoint
# ==========================================

def validate_checkpoint(checkpoint):

    expected_mapping = {
        name: index
        for index, name in enumerate(CLASS_NAMES)
    }

    if checkpoint["class_to_idx"] != expected_mapping:

        raise ValueError(
            "Checkpoint class mapping mismatch."
        )


# ==========================================
# Feature Extraction
# ==========================================

def extract_features(
        model,
        loader,
        model_name,
        split_name
):

    print("\n" + "=" * 55)

    print(
        f"Extracting {model_name} "
        f"Features - {split_name}"
    )

    print("=" * 55)

    all_features = []
    all_labels = []

    start_time = time.perf_counter()

    model.eval()

    with torch.inference_mode():

        for batch_index, (images, labels) in enumerate(
                loader,
                start=1
        ):

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            features = model(images)

            features = features.flatten(1)

            all_features.append(
                features.cpu().numpy()
            )

            all_labels.append(
                labels.numpy()
            )

            if (
                batch_index % 100 == 0
                or batch_index == len(loader)
            ):

                print(
                    f"Batch [{batch_index}/{len(loader)}]"
                )

    features_array = np.concatenate(
        all_features,
        axis=0
    ).astype(np.float32)

    labels_array = np.concatenate(
        all_labels,
        axis=0
    ).astype(np.int64)

    # Validate Extracted Features

    expected_size = (
        2048 if model_name == "ResNet50"
        else 1024
    )

    if features_array.shape != (
        len(loader.dataset),
        expected_size
    ):

        raise ValueError(
            "Unexpected feature dimensions."
        )

    if not np.isfinite(features_array).all():

        raise ValueError(
            "Invalid values in extracted features."
        )

    if len(features_array) != len(labels_array):

        raise ValueError(
            "Features and labels count mismatch."
        )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    # Save Features and Labels

    model_folder = FEATURES_PATH / model_name

    model_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    features_file = (
        model_folder /
        f"{split_name} Features.npy"
    )

    labels_file = (
        model_folder /
        f"{split_name} Labels.npy"
    )

    np.save(
        features_file,
        features_array
    )

    np.save(
        labels_file,
        labels_array
    )

    # Save Image Paths

    image_paths = np.array([
        str(Path(path).relative_to(DATASET_PATH))
        for path, _ in loader.dataset.samples
    ])

    np.save(
        model_folder /
        f"{split_name} Image Paths.npy",
        image_paths
    )

    # Print Results

    print("\n===== Extraction Results =====")

    print(f"Model: {model_name}")
    print(f"Dataset: {split_name}")

    print(
        f"Features Shape: {features_array.shape}"
    )

    print(
        f"Labels Shape: {labels_array.shape}"
    )

    print(
        f"Extraction Time: {elapsed_time:.2f} seconds"
    )

    print("\nClass Distribution:")

    for index, class_name in enumerate(CLASS_NAMES):

        count = np.sum(
            labels_array == index
        )

        print(f"{class_name}: {count}")

    print("\nFeatures Saved Successfully!")
    print("Labels Saved Successfully!")


# ==========================================
# Main Program
# ==========================================

def main():

    total_start = time.perf_counter()

    print("=" * 55)
    print("CNN Feature Extraction for SVM")
    print("=" * 55)

    print(f"\nDevice: {DEVICE}")

    if DEVICE.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print("\n===== Dataset Information =====")

    loaders = load_datasets()

    model_functions = {
        "ResNet50": load_resnet50,
        "GoogLeNet": load_googlenet
    }

    for model_name, load_function in model_functions.items():

        print("\n" + "=" * 55)

        print(f"Loading {model_name}")

        print("=" * 55)

        model = load_function()

        for split_name, loader in loaders.items():

            extract_features(
                model,
                loader,
                model_name,
                split_name
            )

        del model

        if DEVICE.type == "cuda":

            torch.cuda.empty_cache()

    total_time = (
        time.perf_counter() - total_start
    ) / 60

    print("\n" + "=" * 55)

    print("Feature Extraction Completed Successfully!")

    print("Models: ResNet50 and GoogLeNet")

    print(f"Total Time: {total_time:.2f} minutes")

    print(f"Output Directory: {FEATURES_PATH}")

    print("=" * 55)


if __name__ == "__main__":

    main()