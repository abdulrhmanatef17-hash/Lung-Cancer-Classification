import time
import csv
from pathlib import Path
from datetime import datetime

import numpy as np
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import models, transforms

import tkinter as tk
from tkinter import filedialog


# ==========================================
# Configuration
# ==========================================

BASE_PATH = Path(__file__).resolve().parent

MODELS_PATH = BASE_PATH / "Saved Models"

PREDICTIONS_PATH = (
    BASE_PATH / "Results" / "Predictions"
)

PREDICTIONS_PATH.mkdir(
    parents=True,
    exist_ok=True
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = [
    "Adenocarcinoma",
    "Normal",
    "Squamous Cell Carcinoma"
]

CLASS_MAPPING = {
    "lung_aca": 0,
    "lung_n": 1,
    "lung_scc": 2
}


# ==========================================
# Image Preprocessing
# ==========================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ==========================================
# Select Image
# ==========================================

def select_image():

    root = tk.Tk()

    root.withdraw()

    path = filedialog.askopenfilename(

        title="Select Lung Histopathology Image",

        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
            ("All Files", "*.*")
        ]

    )

    root.destroy()

    return path


# ==========================================
# GPU Synchronization
# ==========================================

def synchronize():

    if DEVICE.type == "cuda":

        torch.cuda.synchronize()


# ==========================================
# Load CNN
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

        raise ValueError("Unknown CNN model.")

    model.fc = nn.Linear(
        model.fc.in_features,
        3
    )

    checkpoint = torch.load(

        MODELS_PATH /
        f"{model_name} Best.pth",

        map_location="cpu",

        weights_only=True

    )

    if checkpoint["class_to_idx"] != CLASS_MAPPING:

        raise ValueError(
            "CNN class mapping mismatch."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    return model


# ==========================================
# Load SVM
# ==========================================

def load_svm(model_name):

    svm = joblib.load(

        MODELS_PATH /
        f"{model_name} SVM Best.joblib"

    )

    if not np.array_equal(
        svm.classes_,
        [0, 1, 2]
    ):

        raise ValueError(
            "SVM class mapping mismatch."
        )

    return svm


# ==========================================
# Grad-CAM
# ==========================================

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model

        self.activations = None

        self.gradients = None

        self.handle = target_layer.register_forward_hook(
            self.forward_hook
        )

    def forward_hook(
            self,
            module,
            inputs,
            output
    ):

        self.activations = output.detach()

        if output.requires_grad:

            output.register_hook(
                self.save_gradients
            )

    def save_gradients(self, gradients):

        self.gradients = gradients.detach()

    def generate(self, image_tensor, class_index):

        self.model.zero_grad(
            set_to_none=True
        )

        self.gradients = None

        image_tensor = (
            image_tensor.detach()
            .clone()
            .requires_grad_(True)
        )

        with torch.enable_grad():

            output = self.model(image_tensor)

            score = output[0, class_index]

            score.backward()

        if self.gradients is None:

            raise RuntimeError(
                "Grad-CAM gradients unavailable."
            )

        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (
            weights * self.activations
        ).sum(
            dim=1,
            keepdim=True
        )

        cam = F.relu(cam)

        cam = F.interpolate(

            cam,

            size=(224, 224),

            mode="bilinear",

            align_corners=False

        )

        cam = cam.squeeze().cpu().numpy()

        cam -= cam.min()

        if cam.max() > 0:

            cam /= cam.max()

        return cam

    def close(self):

        self.handle.remove()


# ==========================================
# Create Grad-CAM Overlay
# ==========================================

def create_overlay(image, cam):

    original = np.asarray(

        image.resize((224, 224)),

        dtype=np.float32

    ) / 255.0

    heatmap = plt.get_cmap("jet")(cam)[..., :3]

    overlay = (

        0.60 * original +

        0.40 * heatmap

    )

    return np.clip(
        overlay,
        0,
        1
    )


# ==========================================
# Predict with FC and SVM
# ==========================================

def predict_model(
        model_name,
        cnn,
        svm,
        image_tensor,
        original_image
):

    captured = {}

    def capture_features(
            module,
            inputs
    ):

        captured["features"] = (
            inputs[0].detach()
        )

    handle = cnn.fc.register_forward_pre_hook(
        capture_features
    )

    try:

        # Warm-up

        with torch.inference_mode():

            for _ in range(3):

                cnn(image_tensor)

        synchronize()

        # ==================================
        # FC Prediction
        # ==================================

        start_time = time.perf_counter()

        with torch.inference_mode():

            logits = cnn(image_tensor)

            fc_probabilities = torch.softmax(

                logits,

                dim=1

            )[0].cpu().numpy()

        synchronize()

        fc_time = (

            time.perf_counter() - start_time

        ) * 1000

        fc_index = int(
            np.argmax(fc_probabilities)
        )

        # ==================================
        # SVM Prediction
        # ==================================

        with torch.inference_mode():

            cnn(image_tensor)

            warmup_features = (
                captured["features"]
                .cpu()
                .numpy()
            )

            svm.predict(warmup_features)

            svm.predict_proba(warmup_features)

        synchronize()

        start_time = time.perf_counter()

        with torch.inference_mode():

            cnn(image_tensor)

            features = (
                captured["features"]
                .cpu()
                .numpy()
            )

        svm_index = int(

            svm.predict(features)[0]

        )

        svm_probabilities = (
            svm.predict_proba(features)[0]
        )

        synchronize()

        svm_time = (

            time.perf_counter() - start_time

        ) * 1000

    finally:

        handle.remove()

    # ======================================
    # Grad-CAM for FC Prediction
    # ======================================

    if model_name == "ResNet50":

        target_layer = cnn.layer4[-1]

    else:

        target_layer = cnn.inception5b

    gradcam = GradCAM(
        cnn,
        target_layer
    )

    try:

        cam = gradcam.generate(
            image_tensor,
            fc_index
        )

    finally:

        gradcam.close()

    overlay = create_overlay(
        original_image,
        cam
    )

    # ======================================
    # Return Results
    # ======================================

    fc_result = {

        "Model": f"{model_name} + FC",

        "Class Index": fc_index,

        "Prediction": CLASS_NAMES[fc_index],

        "Confidence": float(
            fc_probabilities[fc_index] * 100
        ),

        "Probabilities": fc_probabilities * 100,

        "Inference Time": fc_time

    }

    svm_result = {

        "Model": f"{model_name} + SVM",

        "Class Index": svm_index,

        "Prediction": CLASS_NAMES[svm_index],

        "Confidence": float(
            svm_probabilities[svm_index] * 100
        ),

        "Probabilities": svm_probabilities * 100,

        "Inference Time": svm_time

    }

    return fc_result, svm_result, overlay


# ==========================================
# Analyse Image
# ==========================================

def analyse_image(image_path):

    original = Image.open(
        image_path
    ).convert("RGB")

    image_tensor = transform(

        original

    ).unsqueeze(0).to(DEVICE)

    results = []

    overlays = {}

    for model_name in [
        "ResNet50",
        "GoogLeNet"
    ]:

        print(f"\nLoading {model_name}...")

        cnn = load_cnn(model_name)

        svm = load_svm(model_name)

        fc_result, svm_result, overlay = predict_model(

            model_name,

            cnn,

            svm,

            image_tensor,

            original

        )

        results.extend([
            fc_result,
            svm_result
        ])

        overlays[model_name] = overlay

        del cnn
        del svm

        if DEVICE.type == "cuda":

            torch.cuda.empty_cache()

    return original, results, overlays


# ==========================================
# Print Predictions
# ==========================================

def print_results(results):

    print("\n" + "=" * 65)

    print("FINAL IMAGE PREDICTIONS")

    print("=" * 65)

    for result in results:

        print(f"\nModel: {result['Model']}")

        print(
            f"Prediction: {result['Prediction']}"
        )

        print(
            f"Confidence: "
            f"{result['Confidence']:.2f}%"
        )

        print(
            f"Inference Time: "
            f"{result['Inference Time']:.4f} ms"
        )

        print("\nClass Probabilities:")

        for name, probability in zip(

            CLASS_NAMES,

            result["Probabilities"]

        ):

            print(
                f"{name}: {probability:.2f}%"
            )

        print("-" * 65)

    classes = {

        result["Class Index"]

        for result in results

    }

    if len(classes) == 1:

        print("\nModel Agreement: All models agree.")

    else:

        print("\nModel Agreement: Models disagree.")


# ==========================================
# Display Results
# ==========================================

def display_results(
        original,
        results,
        overlays,
        output_folder
):

    fig = plt.figure(
        figsize=(16, 10)
    )

    grid = fig.add_gridspec(
        2,
        12,
        height_ratios=[1.3, 1]
    )

    # Original Image

    ax = fig.add_subplot(
        grid[0, 0:4]
    )

    ax.imshow(original)

    ax.set_title(
        "Original Image",
        fontweight="bold"
    )

    ax.axis("off")

    # ResNet50 Grad-CAM

    ax = fig.add_subplot(
        grid[0, 4:8]
    )

    ax.imshow(
        overlays["ResNet50"]
    )

    ax.set_title(
        "ResNet50 + FC Grad-CAM",
        fontweight="bold"
    )

    ax.axis("off")

    # GoogLeNet Grad-CAM

    ax = fig.add_subplot(
        grid[0, 8:12]
    )

    ax.imshow(
        overlays["GoogLeNet"]
    )

    ax.set_title(
        "GoogLeNet + FC Grad-CAM",
        fontweight="bold"
    )

    ax.axis("off")

    # Four Prediction Charts

    short_names = [
        "ACA",
        "Normal",
        "SCC"
    ]

    for index, result in enumerate(results):

        ax = fig.add_subplot(

            grid[
                1,
                index * 3:(index + 1) * 3
            ]

        )

        colors = [

            "#16A34A"
            if i == result["Class Index"]
            else "#94A3B8"

            for i in range(3)

        ]

        bars = ax.bar(

            short_names,

            result["Probabilities"],

            color=colors

        )

        ax.bar_label(

            bars,

            fmt="%.1f%%",

            padding=3,

            fontsize=9

        )

        ax.set_ylim(0, 115)

        ax.set_ylabel(
            "Estimated Probability (%)"
        )

        ax.set_title(

            f"{result['Model']}\n"

            f"{short_names[result['Class Index']]}"

            f" | {result['Confidence']:.2f}%",

            fontweight="bold",

            fontsize=11

        )

        ax.grid(
            axis="y",
            alpha=0.2
        )

        ax.set_axisbelow(True)

    fig.suptitle(

        "LUNG CANCER AI\n"

        "Four-Model Comparative Prediction",

        fontsize=22,

        fontweight="bold"

    )

    fig.text(

        0.5,

        0.02,

        "Academic research only — Not for clinical diagnosis.",

        ha="center",

        fontsize=11,

        color="#64748B"

    )

    fig.tight_layout(
        rect=[0, 0.05, 1, 0.90]
    )

    fig.savefig(

        output_folder /
        "Prediction Comparison.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.show()

    plt.close(fig)


# ==========================================
# Export Results
# ==========================================

def export_results(
        image_path,
        original,
        results,
        overlays
):

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )

    folder = PREDICTIONS_PATH / (

        f"{Path(image_path).stem} {timestamp}"

    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    original.save(
        folder / "Original Image.png"
    )

    for model_name, overlay in overlays.items():

        plt.imsave(

            folder /
            f"{model_name} FC Grad CAM.png",

            overlay

        )

    with open(

        folder / "Prediction Results.csv",

        "w",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "Model",

            "Prediction",

            "Confidence (%)",

            "Adenocarcinoma (%)",

            "Normal (%)",

            "Squamous Cell Carcinoma (%)",

            "Inference Time ms"

        ])

        for result in results:

            writer.writerow([

                result["Model"],

                result["Prediction"],

                result["Confidence"],

                *result["Probabilities"],

                result["Inference Time"]

            ])

    print(f"\nResults Saved: {folder}")

    return folder


# ==========================================
# Main Program
# ==========================================

def main():

    print("=" * 65)

    print("LUNG CANCER AI")

    print("FOUR-MODEL IMAGE PREDICTION")

    print("=" * 65)

    print(f"Device: {DEVICE}")

    image_path = select_image()

    if not image_path:

        print("No image selected.")

        return

    print(f"\nSelected Image: {image_path}")

    original, results, overlays = analyse_image(
        image_path
    )

    print_results(results)

    output_folder = export_results(

        image_path,

        original,

        results,

        overlays

    )

    display_results(

        original,

        results,

        overlays,

        output_folder

    )

    print("\nPrediction Completed Successfully!")


if __name__ == "__main__":

    main()