import ast
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = BASE_DIR / "data" / "raw" / "CBVD-5"
CSV_PATH = RAW_DATA_DIR / "CBVD-5.csv"

IMAGE_DIRS = [
    RAW_DATA_DIR / "labelframes" / "labelframes",
    RAW_DATA_DIR / "labelframes_add" / "labelframes_add",
]

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "cow_crops"
METADATA_DIR = BASE_DIR / "data" / "processed" / "splits"

LABEL_MAP = {
    "0": "stand",
    "1": "lying_down",
    "2": "foraging",
    "3": "drinking_water",
    "4": "rumination",
}

PRIORITY_ORDER = ["3", "2", "4", "1", "0"]

def ensure_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    for class_name in LABEL_MAP.values():
        (OUTPUT_DIR / class_name).mkdir(parents=True, exist_ok=True)


def find_image_path(filename: str) -> Path | None:
    for image_dir in IMAGE_DIRS:
        candidate = image_dir / filename
        if candidate.exists():
            return candidate
    return None


def parse_file_list(file_list_str: str) -> list[str]:
    try:
        parsed = ast.literal_eval(file_list_str)
        if isinstance(parsed, list):
            return parsed
        return []
    except Exception:
        return []


def parse_spatial_coordinates(spatial_str: str) -> tuple[int, int, int, int] | None:
    """
    Expected format like:
    [2,877.618,387.741,321.541,349.912]

    Meaning:
    [shape_id, x, y, width, height]
    """
    try:
        coords = ast.literal_eval(spatial_str)
        if not isinstance(coords, list) or len(coords) != 5:
            return None

        shape_id, x, y, w, h = coords
        if shape_id != 2:
            return None

        left = max(0, int(float(x)))
        top = max(0, int(float(y)))
        right = max(left + 1, int(float(x) + float(w)))
        bottom = max(top + 1, int(float(y) + float(h)))

        return left, top, right, bottom
    except Exception:
        return None


def parse_metadata_labels(metadata_str: str) -> list[str]:
    """
    Expected format like:
    {"1":"0,4"}
    or
    {"1":"0"}

    We only care about attribute id "1".
    """
    try:
        metadata = json.loads(metadata_str)
        raw_value = metadata.get("1", "")

        if not raw_value:
            return []

        labels = [label.strip() for label in raw_value.split(",") if label.strip() != ""]
        return labels
    except Exception:
        return []

def choose_priority_label(labels: list[str]) -> str | None:
    """
    Pick one label from possibly multi-label annotations using priority order.
    """
    for label_id in PRIORITY_ORDER:
        if label_id in labels:
            return label_id
    return None

def clamp_box(box: tuple[int, int, int, int], image_width: int, image_height: int):
    left, top, right, bottom = box

    left = max(0, min(left, image_width - 1))
    top = max(0, min(top, image_height - 1))
    right = max(left + 1, min(right, image_width))
    bottom = max(top + 1, min(bottom, image_height))

    return left, top, right, bottom


def prepare_cow_crops():
    ensure_dirs()

    saved_counts = Counter()
    skipped_counts = Counter()
    missing_images = 0
    total_rows = 0

    manifest_rows = []

    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
        cleaned_rows = [line for line in f if not line.lstrip().startswith("#")]
        fieldnames = ["metadata_id", "file_list", "flags", "temporal_coordinates", "spatial_coordinates", "metadata"]

        reader = csv.DictReader(cleaned_rows, fieldnames=fieldnames)


        print("Using CSV columns:", fieldnames)

        for row_idx, row in enumerate(reader):
            if row_idx % 1000 == 0:
                print(f"Processed {row_idx} rows...")
            total_rows += 1

            file_list = parse_file_list(row.get("file_list", ""))
            if len(file_list) != 1:
                skipped_counts["invalid_file_list"] += 1
                continue

            filename = file_list[0]
            image_path = find_image_path(filename)
            if image_path is None:
                missing_images += 1
                skipped_counts["missing_image"] += 1
                continue

            box = parse_spatial_coordinates(row.get("spatial_coordinates", ""))
            if box is None:
                skipped_counts["invalid_box"] += 1
                continue

            labels = parse_metadata_labels(row.get("metadata", ""))
            if len(labels) == 0:
                skipped_counts["missing_label"] += 1
                continue

            label_id = choose_priority_label(labels)
            if label_id is None:
                skipped_counts["unknown_label"] += 1
                continue

            class_name = LABEL_MAP.get(label_id)
            if class_name is None:
                skipped_counts["unknown_label"] += 1
                continue

            if len(labels) > 1:
                skipped_counts["multi_label_resolved"] += 1

            try:
                image = Image.open(image_path).convert("RGB")
            except Exception:
                skipped_counts["image_open_failed"] += 1
                continue

            image_width, image_height = image.size
            left, top, right, bottom = clamp_box(box, image_width, image_height)

            if right <= left or bottom <= top:
                skipped_counts["bad_clamped_box"] += 1
                continue

            crop = image.crop((left, top, right, bottom))

            crop_width, crop_height = crop.size
            if crop_width < 20 or crop_height < 20:
                skipped_counts["tiny_crop"] += 1
                continue

            output_filename = f"{Path(filename).stem}_row{row_idx}.jpg"
            output_path = OUTPUT_DIR / class_name / output_filename

            try:
                crop.save(output_path, format="JPEG", quality=95)
                saved_counts[class_name] += 1

                manifest_rows.append({
                    "source_image": filename,
                    "crop_file": str(output_path.relative_to(BASE_DIR)),
                    "class_name": class_name,
                    "left": left,
                    "top": top,
                    "right": right,
                    "bottom": bottom,
                })
            except Exception:
                skipped_counts["save_failed"] += 1
                continue

    manifest_path = METADATA_DIR / "cow_crops_manifest.csv"
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "source_image",
            "crop_file",
            "class_name",
            "left",
            "top",
            "right",
            "bottom",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\nCow crop preparation complete.")
    print(f"Total annotation rows read: {total_rows}")
    print(f"Missing source images: {missing_images}")

    print("\nSaved crop counts by class:")
    for class_name in LABEL_MAP.values():
        print(f"  {class_name}: {saved_counts[class_name]}")

    print("\nSkipped rows:")
    for reason, count in skipped_counts.items():
        print(f"  {reason}: {count}")

    print(f"\nManifest saved to: {manifest_path}")
    print(f"Output crops saved under: {OUTPUT_DIR}")

if __name__ == "__main__":
    prepare_cow_crops()