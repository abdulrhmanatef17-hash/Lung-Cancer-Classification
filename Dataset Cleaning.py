from pathlib import Path
import hashlib

DATASET_PATH = Path(__file__).parent / "Dataset"

CLASSES = ["lung_aca", "lung_n", "lung_scc"]

hashes = {}
duplicates = []
conflicts = []
total_images = 0


def calculate_hash(image_path):
    return hashlib.sha256(image_path.read_bytes()).hexdigest()


print("===== Dataset Cleaning =====\n")

for class_name in CLASSES:

    class_path = DATASET_PATH / class_name

    print(f"Checking {class_name}...")

    for image_path in sorted(class_path.iterdir()):

        if not image_path.is_file():
            continue

        if image_path.name.startswith("."):
            continue

        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png"
        ]:
            continue

        total_images += 1

        image_hash = calculate_hash(image_path)

        if image_hash in hashes:

            original_path, original_class = hashes[image_hash]

            if original_class == class_name:
                duplicates.append(
                    (original_path, image_path)
                )
            else:
                conflicts.append(
                    (original_path, image_path)
                )

        else:
            hashes[image_hash] = (image_path, class_name)

    print("Completed\n")


print("===== Cleaning Summary =====")
print("Total Images:", total_images)
print("Unique File Hashes:", len(hashes))
print("Exact Duplicates:", len(duplicates))
print("Class Conflicts:", len(conflicts))

if duplicates:
    print("\n===== Duplicate Images =====")

    for original, duplicate in duplicates:
        print(original.name, "->", duplicate.name)

if conflicts:
    print("\n===== Conflicting Images =====")

    for original, conflict in conflicts:
        print(original, "->", conflict)