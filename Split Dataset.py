from pathlib import Path
from collections import defaultdict
import csv
import random
import shutil

BASE_PATH = Path(__file__).parent

DATASET_PATH = BASE_PATH / "Dataset"
CSV_PATH = BASE_PATH / "lc25000_image_groups.csv"
OUTPUT_PATH = BASE_PATH / "Split Dataset"

CLASSES = ["lung_aca", "lung_n", "lung_scc"]

random.seed(42)

metadata = {}
groups = defaultdict(lambda: defaultdict(list))
group_labels = {}
missing = []

print("===== Group-Based Dataset Splitting =====\n")

# 1. Load CSV

with open(CSV_PATH, encoding="utf-8-sig") as file:

    for row in csv.DictReader(file):

        if row["tissue"] == "lung":

            key = (row["label"], row["filename"])

            if key in metadata:
                raise ValueError(f"Duplicate CSV record: {key}")

            metadata[key] = row["group_id"]

# 2. Match Images with Groups

for class_name in CLASSES:

    for image_path in sorted(
        (DATASET_PATH / class_name).iterdir()
    ):

        if not image_path.is_file():
            continue

        if image_path.name.startswith("."):
            continue

        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png"
        ]:
            continue

        key = (class_name, image_path.name)
        group_id = metadata.get(key)

        if not group_id or not group_id.strip():
            missing.append(image_path)
            continue

        if group_id in group_labels:
            if group_labels[group_id] != class_name:
                raise ValueError(
                    f"Group label conflict: {group_id}"
                )

        group_labels[group_id] = class_name

        groups[class_name][group_id].append(image_path)

# 3. Validate Matching

total_matched = sum(
    len(images)
    for class_groups in groups.values()
    for images in class_groups.values()
)

print("Matched Images:", total_matched)
print("Missing Images:", len(missing))
print("Total Groups:", len(group_labels))

if missing or total_matched != 14195:
    raise ValueError("Dataset matching failed!")

if OUTPUT_PATH.exists():
    raise FileExistsError(
        "Split Dataset folder already exists!"
    )

# 4. Split Groups

split_groups = {
    "Train": set(),
    "Validation": set(),
    "Test": set()
}

counts = {
    "Train": 0,
    "Validation": 0,
    "Test": 0
}

for class_name in CLASSES:

    group_ids = sorted(groups[class_name].keys())
    random.shuffle(group_ids)

    total = len(group_ids)

    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    splits = {
        "Train": group_ids[:train_end],
        "Validation": group_ids[train_end:val_end],
        "Test": group_ids[val_end:]
    }

    print(f"\nClass: {class_name}")
    print("Total Groups:", total)

    for split_name, selected_groups in splits.items():

        destination = (
            OUTPUT_PATH / split_name / class_name
        )

        destination.mkdir(parents=True, exist_ok=True)

        class_count = 0

        for group_id in selected_groups:

            split_groups[split_name].add(group_id)

            for image_path in groups[class_name][group_id]:

                shutil.copy2(
                    image_path,
                    destination / image_path.name
                )

                class_count += 1

        counts[split_name] += class_count

        print(
            f"{split_name}: {class_count} images, "
            f"{len(selected_groups)} groups"
        )

# 5. Check Data Leakage

assert not (
    split_groups["Train"] & split_groups["Validation"]
)

assert not (
    split_groups["Train"] & split_groups["Test"]
)

assert not (
    split_groups["Validation"] & split_groups["Test"]
)

assert sum(counts.values()) == total_matched

# 6. Final Summary

print("\n===== Final Summary =====")

for split_name, count in counts.items():
    percentage = count / total_matched * 100
    print(f"{split_name}: {count} ({percentage:.2f}%)")

print("Total Images:", sum(counts.values()))
print("Group Overlap: 0")
print("Dataset Splitting Completed Successfully!")