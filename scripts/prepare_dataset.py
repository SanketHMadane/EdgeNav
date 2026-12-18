import argparse
from pathlib import Path
import shutil
import yaml


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path("data/raw/golfv3")
OUTPUT = Path("data/processed/navigation")

# Original class IDs from golfv3/data.yaml
# New IDs for our 3-class EdgeNav detector
CLASS_MAP = {
    7: 0,   # Cone -> 0
    18: 1,  # Stop -> 1
    11: 2,  # Person -> 2
}

CLASS_NAMES = [
    "cone",
    "stop_sign",
    "person",
]

SPLIT_MAP = {
    "train": "train",
    "valid": "val",
}


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def process_split(src_split: str, dst_split: str, source: Path = ROOT) -> None:
    src_images = source / src_split / "images"
    src_labels = source / src_split / "labels"

    dst_images = OUTPUT / dst_split / "images"
    dst_labels = OUTPUT / dst_split / "labels"

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    kept_images = 0
    kept_annotations = 0

    for label_file in src_labels.glob("*.txt"):
        new_lines = []

        with label_file.open("r") as f:
            for line in f:
                parts = line.strip().split()

                if len(parts) != 5:
                    continue

                original_class = int(parts[0])

                if original_class not in CLASS_MAP:
                    continue

                new_class = CLASS_MAP[original_class]

                new_lines.append(
                    f"{new_class} {' '.join(parts[1:])}\n"
                )

        # Ignore images with no target objects
        if not new_lines:
            continue

        image_found = False

        for extension in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
            image_path = src_images / f"{label_file.stem}{extension}"

            if image_path.exists():
                shutil.copy2(
                    image_path,
                    dst_images / image_path.name
                )
                image_found = True
                break

        if not image_found:
            print(f"Warning: image not found for {label_file.name}")
            continue

        output_label = dst_labels / label_file.name

        with output_label.open("w") as f:
            f.writelines(new_lines)

        kept_images += 1
        kept_annotations += len(new_lines)

    print(
        f"{src_split}: kept {kept_images} images, "
        f"{kept_annotations} target annotations"
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main(overwrite: bool = False, source: Path = ROOT):
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")

    if OUTPUT.exists():
        if not overwrite:
            raise FileExistsError(
                f"Processed dataset already exists: {OUTPUT}. "
                "Move it or rerun with --overwrite to replace it."
            )
        shutil.rmtree(OUTPUT)

    for src_split, dst_split in SPLIT_MAP.items():
        process_split(src_split, dst_split, source=source)

    # Create our own YOLO dataset configuration
    data = {
        "path": str(OUTPUT.resolve()),
        "train": "train/images",
        "val": "val/images",
        "names": {
            0: "cone",
            1: "stop_sign",
            2: "person",
        },
    }

    with (OUTPUT / "data.yaml").open("w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    print("\nProcessed dataset created at:")
    print(OUTPUT.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the existing processed dataset before rebuilding it.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT,
        help=f"Source dataset directory (default: {ROOT}).",
    )
    args = parser.parse_args()
    main(overwrite=args.overwrite, source=args.source)
