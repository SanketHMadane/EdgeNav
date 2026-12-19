"""Summarize class and object-size distributions in the train/val YOLO labels.

This is a read-only dataset analysis: it never edits images or labels. It writes
CSV and histogram outputs under results/dataset_distribution by default.
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


CLASS_NAMES = {0: "cone", 1: "stop_sign", 2: "person"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val")
HEIGHT_BINS = [0, 20, 40, 80, 160, float("inf")]
HEIGHT_LABELS = ["<20 px", "20–40 px", "40–80 px", "80–160 px", "≥160 px"]
# Area boundaries correspond to square boxes with sides 20, 40, 80, and 160 px.
AREA_BINS = [0, 400, 1600, 6400, 25600, float("inf")]
AREA_LABELS = ["<400 px²", "400–1,600 px²", "1,600–6,400 px²", "6,400–25,600 px²", "≥25,600 px²"]


def find_image(images_dir, stem):
    """Find a paired image by stem, case-insensitively across supported suffixes."""
    matches = [
        path for path in images_dir.iterdir()
        if path.is_file()
        and path.stem.casefold() == stem.casefold()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if len(matches) > 1:
        raise ValueError(f"Multiple images share label stem '{stem}' in {images_dir}")
    return matches[0] if matches else None


def parse_label_file(label_path, image_path, split):
    """Parse normalized YOLO boxes and return instance-level pixel measurements."""
    with Image.open(image_path) as image:
        image_width, image_height = image.size

    rows = []
    for line_number, line in enumerate(label_path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Malformed label at {label_path}:{line_number}: expected 5 fields")
        try:
            class_id = int(parts[0])
            x_center, y_center, width_norm, height_norm = map(float, parts[1:])
        except ValueError as exc:
            raise ValueError(f"Malformed label at {label_path}:{line_number}: invalid number") from exc

        values = (x_center, y_center, width_norm, height_norm)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite bounding box at {label_path}:{line_number}")
        if class_id not in CLASS_NAMES:
            raise ValueError(f"Invalid class ID {class_id} at {label_path}:{line_number}")
        if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
            raise ValueError(f"Invalid normalized center at {label_path}:{line_number}")
        if not (0 < width_norm <= 1 and 0 < height_norm <= 1):
            raise ValueError(f"Invalid normalized dimensions at {label_path}:{line_number}")
        if (
            x_center - width_norm / 2 < 0
            or x_center + width_norm / 2 > 1
            or y_center - height_norm / 2 < 0
            or y_center + height_norm / 2 > 1
        ):
            raise ValueError(f"Bounding box extends outside image at {label_path}:{line_number}")

        width_px = width_norm * image_width
        height_px = height_norm * image_height
        rows.append({
            "split": split,
            "image": image_path.name,
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "width_px": width_px,
            "height_px": height_px,
            "area_px": width_px * height_px,
            "aspect_ratio": width_px / height_px,
        })
    return rows


def analyze_split(dataset_dir, split):
    images_dir = dataset_dir / split / "images"
    labels_dir = dataset_dir / split / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Label directory not found: {labels_dir}")

    images = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    labels = sorted(labels_dir.glob("*.txt"))
    images_by_stem = {}
    for image_path in images:
        images_by_stem.setdefault(image_path.stem.casefold(), []).append(image_path)
    labels_by_stem = {}
    for label_path in labels:
        labels_by_stem.setdefault(label_path.stem.casefold(), []).append(label_path)

    ambiguous_stems = {
        stem for stem in images_by_stem.keys() | labels_by_stem.keys()
        if len(images_by_stem.get(stem, [])) > 1 or len(labels_by_stem.get(stem, [])) > 1
    }
    if ambiguous_stems:
        details = ", ".join(sorted(ambiguous_stems))
        raise ValueError(f"Ambiguous image/label stem pairs in {split}: {details}")

    rows = []
    audit = []
    image_classes = []

    for image_path in images:
        stem = image_path.stem.casefold()
        matching_labels = labels_by_stem.get(stem, [])
        if not matching_labels:
            audit.append({"split": split, "image": image_path.name, "status": "missing_label"})
            image_classes.append({"split": split, "image": image_path.name, "class_ids": set()})
            continue
        label_path = matching_labels[0]
        image_rows = parse_label_file(label_path, image_path, split)
        rows.extend(image_rows)
        audit.append({
            "split": split,
            "image": image_path.name,
            "status": "labeled" if image_rows else "empty_label",
        })
        image_classes.append({
            "split": split,
            "image": image_path.name,
            "class_ids": {row["class_id"] for row in image_rows},
        })

    for label_path in labels:
        if label_path.stem.casefold() not in images_by_stem:
            audit.append({"split": split, "image": label_path.stem, "status": "missing_image"})

    return rows, audit, len(images), image_classes


def build_summary(instances, image_counts):
    rows = []
    for split in SPLITS:
        split_data = instances[instances["split"] == split] if not instances.empty else instances
        total_instances = len(split_data)
        for class_id, class_name in CLASS_NAMES.items():
            class_data = split_data[split_data["class_id"] == class_id]
            rows.append({
                "split": split,
                "class_id": class_id,
                "class_name": class_name,
                "instance_count": len(class_data),
                "instance_percentage": 100 * len(class_data) / total_instances if total_instances else float("nan"),
                "image_count": class_data["image"].nunique(),
                "split_image_count": image_counts[split],
                "mean_height_px": class_data["height_px"].mean(),
                "median_height_px": class_data["height_px"].median(),
                "mean_area_px": class_data["area_px"].mean(),
                "median_area_px": class_data["area_px"].median(),
                "mean_aspect_ratio": class_data["aspect_ratio"].mean(),
                "median_aspect_ratio": class_data["aspect_ratio"].median(),
            })
    return pd.DataFrame(rows)


def build_image_class_summary(image_classes):
    rows = []
    for split in SPLITS:
        split_images = [row for row in image_classes if row["split"] == split]
        total = len(split_images)
        for class_id, class_name in CLASS_NAMES.items():
            count = sum(class_id in row["class_ids"] for row in split_images)
            rows.append({
                "split": split, "class_id": class_id, "class_name": class_name,
                "image_count_with_class": count,
                "image_percentage_with_class": 100 * count / total if total else float("nan"),
                "split_image_count": total,
            })
        rows.append({
            "split": split, "class_id": "single_class", "class_name": "single_class",
            "image_count_with_class": sum(len(row["class_ids"]) == 1 for row in split_images),
            "image_percentage_with_class": 100 * sum(len(row["class_ids"]) == 1 for row in split_images) / total if total else float("nan"),
            "split_image_count": total,
        })
        rows.append({
            "split": split, "class_id": "multiple_classes", "class_name": "multiple_classes",
            "image_count_with_class": sum(len(row["class_ids"]) > 1 for row in split_images),
            "image_percentage_with_class": 100 * sum(len(row["class_ids"]) > 1 for row in split_images) / total if total else float("nan"),
            "split_image_count": total,
        })
    return pd.DataFrame(rows)


def build_size_summary(instances, column, bins, labels):
    data = instances.copy()
    data["size_category"] = pd.cut(data[column], bins=bins, labels=labels, right=False)
    rows = []
    for split in SPLITS:
        split_data = data[data["split"] == split]
        for class_id, class_name in CLASS_NAMES.items():
            class_data = split_data[split_data["class_id"] == class_id]
            denominator = len(class_data)
            counts = class_data["size_category"].value_counts(sort=False)
            for label in labels:
                count = int(counts.get(label, 0))
                rows.append({
                    "split": split, "class_id": class_id, "class_name": class_name,
                    "size_category": label, "instance_count": count,
                    "percentage_within_class": 100 * count / denominator if denominator else float("nan"),
                })
    return pd.DataFrame(rows)


def create_histograms(instances, output_dir):
    for measurement, label, filename in (
        ("height_px", "Bounding-box height (pixels)", "height_histograms.png"),
        ("area_px", "Bounding-box area (pixels²)", "area_histograms.png"),
    ):
        fig, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=False)
        for axis, split in zip(axes, SPLITS):
            split_data = instances[instances["split"] == split]
            for class_id, class_name in CLASS_NAMES.items():
                values = split_data.loc[split_data["class_id"] == class_id, measurement]
                if not values.empty:
                    axis.hist(values, bins=40, alpha=0.5, label=class_name)
            axis.set_title(f"{split.title()} split")
            axis.set_ylabel("Object instances")
            axis.grid(True, alpha=0.25)
            handles, labels = axis.get_legend_handles_labels()
            if handles:
                axis.legend(title="Class")
        axes[-1].set_xlabel(label)
        fig.suptitle(f"{label} distribution by class and split")
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/navigation"))
    parser.add_argument("--output", type=Path, default=Path("results/dataset_distribution"))
    args = parser.parse_args()

    all_rows, all_audit, all_image_classes, image_counts = [], [], [], {}
    for split in SPLITS:
        rows, audit, image_count, image_classes = analyze_split(args.dataset, split)
        all_rows.extend(rows)
        all_audit.extend(audit)
        all_image_classes.extend(image_classes)
        image_counts[split] = image_count

    instances = pd.DataFrame(all_rows, columns=[
        "split", "image", "class_id", "class_name", "width_px", "height_px", "area_px", "aspect_ratio"
    ])
    summary = build_summary(instances, image_counts)
    image_summary = build_image_class_summary(all_image_classes)
    height_summary = build_size_summary(instances, "height_px", HEIGHT_BINS, HEIGHT_LABELS)
    area_summary = build_size_summary(instances, "area_px", AREA_BINS, AREA_LABELS)
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "dataset_distribution_summary.csv", index=False)
    image_summary.to_csv(args.output / "image_class_distribution.csv", index=False)
    height_summary.to_csv(args.output / "height_distribution.csv", index=False)
    area_summary.to_csv(args.output / "area_distribution.csv", index=False)
    pd.DataFrame(all_audit).to_csv(args.output / "image_label_audit.csv", index=False)
    instances.to_csv(args.output / "object_size_instances.csv", index=False)
    create_histograms(instances, args.output)

    print(f"Train images: {image_counts['train']}; validation images: {image_counts['val']}")
    for split in SPLITS:
        statuses = [row["status"] for row in all_audit if row["split"] == split]
        print(
            f"{split}: labeled={statuses.count('labeled')}, "
            f"empty_labels={statuses.count('empty_label')}, "
            f"missing_labels={statuses.count('missing_label')}, "
            f"orphan_labels={statuses.count('missing_image')}, "
            f"annotations={sum(row['split'] == split for row in all_rows)}"
        )
    print(image_summary.to_string(index=False))
    print(f"Instance-level measurements: {len(instances)}")
    print(f"Summary CSV and plots saved under: {args.output.resolve()}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
