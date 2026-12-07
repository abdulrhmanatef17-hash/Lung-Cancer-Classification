from pathlib import Path
import csv

BASE_PATH = Path(__file__).parent

CSV_PATH = BASE_PATH / "lc25000_image_groups.csv"
DATASET_PATH = BASE_PATH / "Dataset"

print("===== Group Validation =====\n")

with open(CSV_PATH, "r", encoding="utf-8-sig") as file:

    reader = csv.DictReader(file)

    print("CSV Columns:")
    print(reader.fieldnames)

    rows = list(reader)

    print("\nTotal CSV Records:", len(rows))

    print("\n===== Sample Records =====")

    for row in rows[:3]:
        print(row)

    print("\n===== Lung Sample Records =====")

    lung_rows = [
        row for row in rows
        if any(
            str(value).lower().startswith("lung")
            for value in row.values()
        )
    ]

    print("Total Lung Records:", len(lung_rows))

    for row in lung_rows[:3]:
        print(row)