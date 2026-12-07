from pathlib import Path
import hashlib
import shutil

BASE_PATH = Path(__file__).parent

DATASET_PATH = BASE_PATH / "Dataset"
DUPLICATES_PATH = BASE_PATH / "Duplicate Images"

CLASSES = ["lung_aca", "lung_n", "lung_scc"]

total_removed = 0
total_remaining = 0

print("===== Remove Duplicates =====\n")

for class_name in CLASSES:

    class_path = DATASET_PATH / class_name
    destination = DUPLICATES_PATH / class_name

    destination.mkdir(parents=True, exist_ok=True)

    hashes = set()
    removed = 0
    remaining = 0

    for image_path in sorted(class_path.iterdir()):

        if not image_path.is_file():
            continue

        if image_path.name.startswith("."):
            continue

        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png"
        ]:
            continue

        image_hash = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()

        if image_hash in hashes:

            target = destination / image_path.name

            if target.exists():
                raise FileExistsError(target)

            shutil.move(str(image_path), str(target))
            removed += 1

        else:
            hashes.add(image_hash)
            remaining += 1

    total_removed += removed
    total_remaining += remaining

    print(f"Class: {class_name}")
    print(f"Duplicates Removed: {removed}")
    print(f"Remaining Images: {remaining}")
    print()

print("===== Final Summary =====")
print("Total Duplicates Removed:", total_removed)
print("Total Remaining Images:", total_remaining)