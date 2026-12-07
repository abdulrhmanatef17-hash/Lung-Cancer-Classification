import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 3

# Select Device

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load Pre-trained GoogLeNet

model = models.googlenet(
    weights=models.GoogLeNet_Weights.DEFAULT,
    aux_logits=True
)

# Disable Auxiliary Classifiers

model.aux_logits = False
model.aux1 = None
model.aux2 = None

# Freeze Pre-trained Layers

for param in model.parameters():
    param.requires_grad = False

# Replace Classification Layer

input_features = model.fc.in_features

model.fc = nn.Linear(
    input_features,
    NUM_CLASSES
)

# Move Model to GPU

model = model.to(device)

# Calculate Model Parameters

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

frozen_params = total_params - trainable_params

# Model Information

print("===== GoogLeNet Model =====\n")

print("Device:", device)
print("Pre-trained Weights: ImageNet")
print("Input Features:", input_features)
print("Output Classes:", NUM_CLASSES)
print("Auxiliary Classifiers: Disabled")

print("\n===== Model Parameters =====")

print("Total Parameters:", total_params)
print("Trainable Parameters:", trainable_params)
print("Frozen Parameters:", frozen_params)

print("\nClassification Layer:")
print(model.fc)

# Test Forward Pass

model.eval()

sample = torch.randn(
    1, 3, 224, 224
).to(device)

with torch.no_grad():
    output = model(sample)

print("\n===== Forward Pass Test =====")

print("Input Shape:", sample.shape)
print("Output Shape:", output.shape)

print("\nGoogLeNet Created Successfully!")