from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models, transforms

from PIL import Image

import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Configuration
# ==========================================

BASE_PATH = Path(__file__).parent

DATASET_PATH = BASE_PATH / "Split Dataset" / "Test"
MODELS_PATH = BASE_PATH / "Saved Models"
OUTPUT_PATH = BASE_PATH / "Results" / "Grad CAM"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
NUM_CLASSES = 3
IMAGES_PER_CLASS = 3

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = {
    "lung_aca": "Adenocarcinoma",
    "lung_n": "Normal",
    "lung_scc": "Squamous Cell Carcinoma"
}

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
# Load Trained Models
# ==========================================

def load_model(model_name):

    if model_name == "ResNet50":

        model = models.resnet50(
            weights=None
        )

        target_layer = model.layer4[-1]

    elif model_name == "GoogLeNet":

        model = models.googlenet(
            weights=None,
            aux_logits=False,
            transform_input=True,
            init_weights=False
        )

        target_layer = model.inception5b

    else:

        raise ValueError("Unknown Model")

    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    checkpoint = torch.load(
        MODELS_PATH / f"{model_name} Best.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    class_to_idx = checkpoint["class_to_idx"]

    idx_to_class = {
        index: name
        for name, index in class_to_idx.items()
    }

    return model, target_layer, idx_to_class


# ==========================================
# Grad-CAM Class
# ==========================================

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None
        self.gradients = None

        self.handle = target_layer.register_forward_hook(
            self.save_activations
        )

    def save_activations(self, module, inputs, output):

        self.activations = output.detach()

        output.register_hook(
            self.save_gradients
        )

    def save_gradients(self, gradients):

        self.gradients = gradients.detach()

    def generate(self, image_tensor):

        self.model.zero_grad(set_to_none=True)

        image_tensor = (
            image_tensor.detach()
            .requires_grad_(True)
        )

        # Forward Pass

        outputs = self.model(image_tensor)

        probabilities = torch.softmax(
            outputs, dim=1
        )

        predicted_class = outputs.argmax(
            dim=1
        ).item()

        confidence = probabilities[
            0, predicted_class
        ].item()

        # Backward Pass

        score = outputs[0, predicted_class]

        score.backward()

        # Global Average Pooling of Gradients

        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        # Weighted Activation Maps

        cam = (
            weights * self.activations
        ).sum(
            dim=1,
            keepdim=True
        )

        # ReLU

        cam = F.relu(cam)

        # Resize Heatmap

        cam = F.interpolate(
            cam,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().cpu().numpy()

        # Normalize Heatmap

        cam = cam - cam.min()

        if cam.max() > 0:

            cam = cam / cam.max()

        return cam, predicted_class, confidence

    def close(self):

        self.handle.remove()


# ==========================================
# Create Heatmap Overlay
# ==========================================

def create_overlay(original_image, cam):

    original = np.array(
        original_image.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )
    ) / 255.0

    heatmap = plt.get_cmap("jet")(cam)

    heatmap = heatmap[:, :, :3]

    overlay = (
        0.55 * original +
        0.45 * heatmap
    )

    overlay = np.clip(
        overlay, 0, 1
    )

    return overlay


# ==========================================
# Load Both Models
# ==========================================

print("===== Grad-CAM Analysis =====\n")

print("Device:", device)

resnet, resnet_layer, resnet_classes = load_model(
    "ResNet50"
)

google, google_layer, google_classes = load_model(
    "GoogLeNet"
)

resnet_cam = GradCAM(
    resnet,
    resnet_layer
)

google_cam = GradCAM(
    google,
    google_layer
)

print("ResNet50 Loaded Successfully!")
print("GoogLeNet Loaded Successfully!")

# ==========================================
# Process Test Images
# ==========================================

total_images = 0

for class_name in CLASS_NAMES:

    class_path = DATASET_PATH / class_name

    images = sorted([
        path
        for path in class_path.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in [
            ".jpg", ".jpeg", ".png"
        ]
    ])

    selected_images = images[:IMAGES_PER_CLASS]

    print(f"\nActual Class: {CLASS_NAMES[class_name]}")

    for image_path in selected_images:

        original_image = Image.open(
            image_path
        ).convert("RGB")

        image_tensor = transform(
            original_image
        ).unsqueeze(0).to(device)

        # ResNet50 Grad-CAM

        cam1, prediction1, confidence1 = (
            resnet_cam.generate(image_tensor)
        )

        # GoogLeNet Grad-CAM

        cam2, prediction2, confidence2 = (
            google_cam.generate(image_tensor)
        )

        resnet_prediction = CLASS_NAMES[
            resnet_classes[prediction1]
        ]

        google_prediction = CLASS_NAMES[
            google_classes[prediction2]
        ]

        overlay1 = create_overlay(
            original_image,
            cam1
        )

        overlay2 = create_overlay(
            original_image,
            cam2
        )

        # ==================================
        # Visualisation
        # ==================================

        fig, axes = plt.subplots(
            1, 3,
            figsize=(15, 5)
        )

        axes[0].imshow(original_image)

        axes[0].set_title(
            "Original Image\n"
            f"Actual: {CLASS_NAMES[class_name]}"
        )

        axes[1].imshow(overlay1)

        axes[1].set_title(
            "ResNet50 Grad-CAM\n"
            f"{resnet_prediction}\n"
            f"Confidence: {confidence1 * 100:.2f}%"
        )

        axes[2].imshow(overlay2)

        axes[2].set_title(
            "GoogLeNet Grad-CAM\n"
            f"{google_prediction}\n"
            f"Confidence: {confidence2 * 100:.2f}%"
        )

        for ax in axes:

            ax.axis("off")

        fig.suptitle(
            "Lung Histopathology - Grad-CAM Comparison",
            fontsize=16,
            fontweight="bold"
        )

        fig.tight_layout()

        output_file = OUTPUT_PATH / (
            f"{class_name} {image_path.stem}.png"
        )

        fig.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        total_images += 1

        print(f"\nImage: {image_path.name}")

        print(
            f"ResNet50: {resnet_prediction} "
            f"({confidence1 * 100:.2f}%)"
        )

        print(
            f"GoogLeNet: {google_prediction} "
            f"({confidence2 * 100:.2f}%)"
        )

        print("Grad-CAM Saved!")

# ==========================================
# Release Hooks
# ==========================================

resnet_cam.close()
google_cam.close()

# ==========================================
# Final Summary
# ==========================================

print("\n" + "=" * 50)

print("Grad-CAM Completed Successfully!")

print("Total Images:", total_images)
print("Total Heatmaps:", total_images * 2)

print("Output Directory:")
print(OUTPUT_PATH)

print("=" * 50)