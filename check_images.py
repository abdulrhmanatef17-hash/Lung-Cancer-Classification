
from pathlib import Path
from PIL import Image

folders = ["lung_aca", "lung_n", "lung_scc"]

for folder in folders:
    path = Path("Dataset") / folder
    valid = 0
    bad = 0

    for file in path.iterdir():
        if file.name.startswith("._"):
            continue

        try:
            with Image.open(file) as img:
                img.verify()
            valid += 1
        except Exception:
            bad += 1

    print(f"{folder}: Valid={valid}, Bad={bad}")
