from pathlib import Path
from PIL import Image
from collections import Counter

DATASET_PATH = Path(__file__).parent / "Dataset"

CLASSES = ["lung_aca", "lung_n", "lung_scc"]

total_images = 0
image_sizes = Counter()
corrupted_images = []
class_counts = {}

print("===== Dataset Analysis =====\n")

for class_name in CLASSES:

    class_path = DATASET_PATH / class_name

    images = [
        file for file in class_path.iterdir()
        if file.is_file()
        and file.suffix.lower() in [".jpg", ".jpeg", ".png"]
        and not file.name.startswith(".")
    ]

    class_counts[class_name] = len(images)
    total_images += len(images)

    print(f"Analyzing {class_name}...")
    print(f"Number of Images: {len(images)}")

    for image_path in images:
        try:
            with Image.open(image_path) as img:
                img.load()
                image_sizes[img.size] += 1

        except Exception:
            corrupted_images.append(image_path)

    print("Completed\n")

print("===== Dataset Summary =====")

print("Total Images:", total_images)
print("Number of Classes:", len(CLASSES))
print("Image Dimensions:", dict(image_sizes))
print("Corrupted Images:", len(corrupted_images))

print("\n===== Class Distribution =====")

for class_name, count in class_counts.items():
    percentage = count / total_images * 100 if total_images else 0
    print(f"{class_name}: {count} ({percentage:.2f}%)")

if corrupted_images:
    print("\n===== Corrupted Files =====")
    for path in corrupted_images:
        print(path)