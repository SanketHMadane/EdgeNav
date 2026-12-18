"""Experiment 01: class-wise object-size analysis of detection failures.

Matching is greedy, class-specific, and one-to-one. Predictions are first
filtered at CONF_THRESHOLD. Candidate pairs are sorted by IoU descending and
accepted at IOU_THRESHOLD. IoU >= GOOD_IOU_THRESHOLD is "matched";
IOU_THRESHOLD <= IoU < GOOD_IOU_THRESHOLD is "partial_localization"; a GT
object without an accepted pair is a "miss". Recall counts matched and partial
localization objects as detected. Unmatched predictions are false positives
and are reported separately from GT miss-rate metrics.

Area bins are fixed in pixel^2: <400, 400-1600, 1600-6400, 6400-25600,
>=25600. These correspond to square boxes with side lengths 20, 40, 80, and
160 px, making them interpretable alongside the requested height bins. They
are not quantiles; use the generated distribution summaries to assess how
well populated each group is for this dataset.
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from ultralytics import YOLO


CLASS_NAMES = {0: "cone", 1: "stop_sign", 2: "person"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGE_SIZE = 640
CONF_THRESHOLD = 0.05
IOU_THRESHOLD = 0.20
GOOD_IOU_THRESHOLD = 0.50

HEIGHT_EDGES = [0, 20, 40, 80, 160, float("inf")]
HEIGHT_LABELS = ["<20 px", "20–40 px", "40–80 px", "80–160 px", "≥160 px"]
AREA_EDGES = [0, 400, 1600, 6400, 25600, float("inf")]
AREA_LABELS = ["<400", "400–1,600", "1,600–6,400", "6,400–25,600", "≥25,600"]
ASPECT_EDGES = [0, 0.5, 0.75, 1.0, 1.5, 2.0, float("inf")]
ASPECT_LABELS = ["<0.5", "0.5–0.75", "0.75–1.0", "1.0–1.5", "1.5–2.0", "≥2.0"]


def calculate_iou(box_a, box_b):
    """IoU for pixel-coordinate boxes in xyxy format."""
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def load_ground_truth(label_path, width, height, image_name):
    """Load normalized YOLO labels; fail explicitly on malformed annotations."""
    objects = []
    if not label_path.exists():
        return objects
    for line_number, line in enumerate(label_path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Malformed annotation {label_path}:{line_number}: expected 5 fields")
        try:
            class_id = int(parts[0])
            xc, yc, box_w, box_h = map(float, parts[1:])
        except ValueError as exc:
            raise ValueError(f"Malformed annotation {label_path}:{line_number}: non-numeric value") from exc
        if class_id not in CLASS_NAMES:
            raise ValueError(f"Invalid class ID {class_id} at {label_path}:{line_number}")
        if not all(math.isfinite(value) for value in (xc, yc, box_w, box_h)):
            raise ValueError(f"Non-finite box at {label_path}:{line_number}")
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < box_w <= 1 and 0 < box_h <= 1):
            raise ValueError(f"Invalid normalized box at {label_path}:{line_number}")
        if xc - box_w / 2 < 0 or xc + box_w / 2 > 1 or yc - box_h / 2 < 0 or yc + box_h / 2 > 1:
            raise ValueError(f"Bounding box extends outside image at {label_path}:{line_number}")
        x1, y1 = (xc - box_w / 2) * width, (yc - box_h / 2) * height
        x2, y2 = (xc + box_w / 2) * width, (yc + box_h / 2) * height
        objects.append({"image": image_name, "class_id": class_id, "box": [x1, y1, x2, y2]})
    return objects


def match_objects(gt_objects, predictions, iou_threshold):
    """Greedy class-specific one-to-one matching; return matches and unmatched indices."""
    candidates = []
    for gi, gt in enumerate(gt_objects):
        for pi, pred in enumerate(predictions):
            if gt["class_id"] == pred["class_id"]:
                candidates.append((calculate_iou(gt["box"], pred["box"]), gi, pi))
    candidates.sort(key=lambda item: item[0], reverse=True)
    used_gt, used_pred, matches = set(), set(), {}
    for iou, gi, pi in candidates:
        if iou < iou_threshold:
            break
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        matches[gi] = (pi, iou)
    return matches, set(range(len(gt_objects))) - used_gt, set(range(len(predictions))) - used_pred


def best_same_class_ious(gt_objects, predictions):
    """Return each GT object's best same-class IoU and prediction confidence."""
    best = {}
    for gt_index, gt in enumerate(gt_objects):
        candidates = [
            (calculate_iou(gt["box"], pred["box"]), pred["confidence"])
            for pred in predictions
            if pred["class_id"] == gt["class_id"]
        ]
        best[gt_index] = max(candidates, key=lambda item: item[0]) if candidates else (float("nan"), float("nan"))
    return best


def dimensions(box):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    return width, height, width * height, width / height


def summarize(objects, group_column=None):
    """Aggregate GT metrics by class, optionally by one size group."""
    groups = ["class_id", "class_name"]
    if group_column:
        groups.append(group_column)
    rows = []
    for keys, frame in objects.groupby(groups, observed=False, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(groups, keys))
        counts = frame["status"].value_counts()
        total = len(frame)
        matched, partial, misses = (int(counts.get(s, 0)) for s in ("matched", "partial_localization", "miss"))
        row.update({
            "gt_count": total, "matched_count": matched,
            "partial_localization_count": partial, "miss_count": misses,
            "recall": (matched + partial) / total if total else float("nan"),
            "miss_rate": misses / total if total else float("nan"),
        })
        for field in ("height_px", "area_px", "aspect_ratio"):
            row[f"mean_{field}"] = frame[field].mean()
            row[f"median_{field}"] = frame[field].median()
        rows.append(row)
    return pd.DataFrame(rows)


def plot_miss_rate(summary, group_column, output_path, title, xlabel):
    fig, ax = plt.subplots(figsize=(10, 6))
    for class_id, class_name in CLASS_NAMES.items():
        subset = summary[summary["class_id"] == class_id]
        if not subset.empty:
            ax.plot(subset[group_column].astype(str), subset["miss_rate"], marker="o", label=class_name)
    ax.set(title=title, xlabel=xlabel, ylabel="Miss rate")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    if ax.lines:
        ax.legend(title="Class")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def create_plots(objects, height_summary, area_summary, aspect_summary, output_dir):
    plot_miss_rate(height_summary, "height_bin", output_dir / "miss_rate_by_height.png", "Miss rate by GT height", "GT box height")
    plot_miss_rate(area_summary, "area_bin", output_dir / "miss_rate_by_area.png", "Miss rate by GT area", "GT box area (pixels²)")
    plot_miss_rate(aspect_summary, "aspect_bin", output_dir / "miss_rate_by_aspect_ratio.png", "Miss rate by GT aspect ratio", "GT width / height")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for class_id, class_name in CLASS_NAMES.items():
        vals = objects.loc[objects.class_id == class_id, "height_px"]
        if not vals.empty:
            axes[class_id].hist(vals, bins=30, alpha=0.75)
        axes[class_id].set(title=class_name, xlabel="GT height (px)", ylabel="Object count")
    fig.suptitle("Ground-truth object-height distributions")
    fig.tight_layout()
    fig.savefig(output_dir / "class_size_distributions.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    for status in ("matched", "partial_localization", "miss"):
        values = objects.loc[objects.status == status, "height_px"]
        if len(values):
            ax.hist(values, bins=30, alpha=0.5, label=f"{status} (n={len(values)})")
    ax.set(title="Detected and missed GT object heights", xlabel="GT height (px)", ylabel="Object count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "detected_vs_missed_heights.png", dpi=160)
    plt.close(fig)


def run_analysis(model_path, dataset_path, output_dir, confidence, iou_threshold, image_size):
    val_images, val_labels = dataset_path / "val/images", dataset_path / "val/labels"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    if not val_images.is_dir():
        raise FileNotFoundError(f"Validation images not found: {val_images}")
    if not val_labels.is_dir():
        raise FileNotFoundError(f"Validation labels directory not found: {val_labels}")
    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(model_path)
    images = sorted(p for p in val_images.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"No supported validation images found in {val_images}")

    image_audit, object_rows, false_positive_rows = [], [], []
    for image_path in images:
        label_path = val_labels / f"{image_path.stem}.txt"
        if not label_path.is_file():
            image_audit.append({"image": image_path.name, "label_status": "missing", "gt_count": 0})
            gt = []
        else:
            gt = load_ground_truth(label_path, *Image.open(image_path).size, image_path.name)
            image_audit.append({"image": image_path.name, "label_status": "empty" if not gt else "present", "gt_count": len(gt)})
        result = model.predict(source=image_path, imgsz=image_size, conf=confidence, verbose=False)[0]
        predictions = []
        if result.boxes is not None:
            for box, cls, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                class_id = int(cls)
                if class_id in CLASS_NAMES:
                    predictions.append({"class_id": class_id, "box": box.tolist(), "confidence": float(conf)})
        matches, unmatched_gt, unmatched_pred = match_objects(gt, predictions, iou_threshold)
        best_ious = best_same_class_ious(gt, predictions)
        image_audit[-1]["prediction_count"] = len(predictions)
        image_audit[-1]["unmatched_prediction_count"] = len(unmatched_pred)
        for gi, obj in enumerate(gt):
            width, height, area, aspect = dimensions(obj["box"])
            if gi not in matches:
                status = "miss"
                best_iou, pred_conf = best_ious[gi]
            else:
                pi, best_iou = matches[gi]
                pred_conf = predictions[pi]["confidence"]
                status = "matched" if best_iou >= GOOD_IOU_THRESHOLD else "partial_localization"
            object_rows.append({
                "image": image_path.name, "class_id": obj["class_id"],
                "class_name": CLASS_NAMES[obj["class_id"]], "status": status,
                "best_matching_iou": best_iou, "matching_prediction_confidence": pred_conf,
                "width_px": width, "height_px": height, "area_px": area,
                "aspect_ratio": aspect,
            })
        for pi in sorted(unmatched_pred):
            pred = predictions[pi]
            w, h, area, aspect = dimensions(pred["box"])
            false_positive_rows.append({"image": image_path.name, "class_id": pred["class_id"], "class_name": CLASS_NAMES[pred["class_id"]], "confidence": pred["confidence"], "width_px": w, "height_px": h, "area_px": area, "aspect_ratio": aspect})

    objects = pd.DataFrame(object_rows, columns=["image", "class_id", "class_name", "status", "best_matching_iou", "matching_prediction_confidence", "width_px", "height_px", "area_px", "aspect_ratio"])
    if objects.empty:
        raise ValueError("Validation images contain no ground-truth objects for the configured classes")
    objects["height_bin"] = pd.cut(objects.height_px, HEIGHT_EDGES, labels=HEIGHT_LABELS, right=False)
    objects["area_bin"] = pd.cut(objects.area_px, AREA_EDGES, labels=AREA_LABELS, right=False)
    objects["aspect_bin"] = pd.cut(objects.aspect_ratio, ASPECT_EDGES, labels=ASPECT_LABELS, right=False)

    class_summary = summarize(objects)
    height_summary = summarize(objects, "height_bin")
    area_summary = summarize(objects, "area_bin")
    aspect_summary = summarize(objects, "aspect_bin")
    objects.to_csv(output_dir / "object_results.csv", index=False)
    class_summary.to_csv(output_dir / "class_summary.csv", index=False)
    height_summary.to_csv(output_dir / "height_summary.csv", index=False)
    area_summary.to_csv(output_dir / "area_summary.csv", index=False)
    aspect_summary.to_csv(output_dir / "aspect_ratio_summary.csv", index=False)
    pd.DataFrame(image_audit).to_csv(output_dir / "image_audit.csv", index=False)
    pd.DataFrame(false_positive_rows, columns=["image", "class_id", "class_name", "confidence", "width_px", "height_px", "area_px", "aspect_ratio"]).to_csv(output_dir / "false_positives.csv", index=False)
    create_plots(objects, height_summary, area_summary, aspect_summary, output_dir)

    print("Matching: class-specific greedy one-to-one; candidate pairs sorted by IoU descending.")
    print(f"Confidence threshold: {confidence:.3f}; IoU match threshold: {iou_threshold:.3f}; good localization: {GOOD_IOU_THRESHOLD:.2f}.")
    print("Recall counts matched + partial_localization; miss_rate counts GT objects with no match at the IoU threshold.")
    present_labels = sum(r["label_status"] == "present" for r in image_audit)
    empty_labels = sum(r["label_status"] == "empty" for r in image_audit)
    missing_labels = sum(r["label_status"] == "missing" for r in image_audit)
    print(f"Validation images: {len(image_audit)}")
    print(f"Label files: present={present_labels}, empty={empty_labels}, missing={missing_labels}")
    print(f"Ground-truth annotations loaded: {len(object_rows)}")
    print("Previously reported counts: 4,776 preprocessed annotations vs 4,763 Ultralytics validation instances (difference: 13). Compare this audit count and label files against the validator's exact dataset YAML, split, class filtering, and invalid-label handling; no labels are changed by this script.")
    print(f"Unmatched predictions (false positives): {len(false_positive_rows)}; saved separately.")
    print(f"Results saved to {output_dir.resolve()}")
    print("\nClass summary:\n", class_summary.round(3).to_string(index=False))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/detect/runs/detect/yolo26n_navigation_baseline/weights/best.pt"))
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/navigation"))
    parser.add_argument("--output", type=Path, default=Path("results/experiment_01"))
    parser.add_argument("--confidence", type=float, default=CONF_THRESHOLD)
    parser.add_argument("--iou", type=float, default=IOU_THRESHOLD)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1 or not 0 <= args.iou <= 1 or args.imgsz <= 0:
        parser.error("confidence and IoU must be in [0, 1], and imgsz must be positive")
    return args


def main():
    args = parse_args()
    run_analysis(args.model, args.dataset, args.output, args.confidence, args.iou, args.imgsz)


if __name__ == "__main__":
    main()
