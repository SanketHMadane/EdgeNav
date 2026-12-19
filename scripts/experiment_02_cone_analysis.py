"""Experiment 02: cone scale, localization, and confidence analysis.

Run from the repository root. Matching is greedy and one-to-one. Detections
are confidence-filtered first; IoU >= 0.20 is a match, with >= 0.50 called
matched and 0.20–<0.50 called partial. A miss has no same-class match at 0.20.
For misses, the best sub-threshold prediction confidence is reported only as a
diagnostic candidate, never counted as a detection.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASS_ID = 0
CLASS_NAME = "cone"
HEIGHT_EDGES = [0, 20, 40, 80, 160, float("inf")]
HEIGHT_LABELS = ["<20 px", "20–40 px", "40–80 px", "80–160 px", "≥160 px"]
# Area edges correspond to square boxes with sides 20, 40, 80, and 160 px.
AREA_EDGES = [0, 400, 1600, 6400, 25600, float("inf")]
AREA_LABELS = ["<400", "400–1,600", "1,600–6,400", "6,400–25,600", "≥25,600"]
IOU_THRESHOLD = 0.20
GOOD_IOU = 0.50
CONFIDENCE = 0.05
IMAGE_SIZE = 640


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def read_cones(label_path, image_size):
    width, height = image_size
    boxes = []
    if not label_path.is_file():
        return boxes
    for line_no, line in enumerate(label_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Malformed label {label_path}:{line_no}; expected 5 fields")
        try:
            cls, xc, yc, wn, hn = int(fields[0]), *map(float, fields[1:])
        except ValueError as exc:
            raise ValueError(f"Invalid label value {label_path}:{line_no}") from exc
        if cls != CLASS_ID:
            continue
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < wn <= 1 and 0 < hn <= 1):
            raise ValueError(f"Invalid normalized cone box {label_path}:{line_no}")
        if xc - wn / 2 < 0 or xc + wn / 2 > 1 or yc - hn / 2 < 0 or yc + hn / 2 > 1:
            raise ValueError(f"Cone box outside image {label_path}:{line_no}")
        boxes.append([(xc - wn / 2) * width, (yc - hn / 2) * height,
                      (xc + wn / 2) * width, (yc + hn / 2) * height])
    return boxes


def collect_split(dataset, split):
    images_dir = dataset / split / "images"
    labels_dir = dataset / split / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"Expected {images_dir} and {labels_dir}")
    rows = []
    for image_path in sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
        with Image.open(image_path) as image:
            boxes = read_cones(labels_dir / f"{image_path.stem}.txt", image.size)
        for box in boxes:
            w, h = box[2] - box[0], box[3] - box[1]
            rows.append({"split": split, "image": image_path.name, "box": box,
                         "height_px": h, "area_px": w * h})
    return rows


def size_comparison(train_rows, val_rows):
    rows = []
    for metric, edges, labels in (("height_px", HEIGHT_EDGES, HEIGHT_LABELS),
                                  ("area_px", AREA_EDGES, AREA_LABELS)):
        for split, data in (("train", train_rows), ("val", val_rows)):
            values = pd.Series([row[metric] for row in data], dtype="float64")
            bins = pd.cut(values, edges, labels=labels, right=False)
            total = len(values)
            counts = bins.value_counts(sort=False)
            for label in labels:
                count = int(counts.get(label, 0))
                rows.append({"measurement": metric, "split": split, "bin": label,
                             "cone_count": count,
                             "percentage_of_split_cones": 100 * count / total if total else float("nan")})
    return pd.DataFrame(rows)


def match_cones(gt_boxes, predictions):
    pairs = sorted(((iou(gt, pred["box"]), gi, pi)
                    for gi, gt in enumerate(gt_boxes)
                    for pi, pred in enumerate(predictions)), reverse=True)
    matches, used_gt, used_pred = {}, set(), set()
    for overlap, gi, pi in pairs:
        if overlap < IOU_THRESHOLD:
            break
        if gi not in used_gt and pi not in used_pred:
            matches[gi] = (pi, overlap)
            used_gt.add(gi)
            used_pred.add(pi)
    return matches


def draw_case(image_path, gt_boxes, predictions, target_box, status, output_path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for box in gt_boxes:
        draw.rectangle(box, outline="lime", width=3)
    for pred in predictions:
        box = pred["box"]
        draw.rectangle(box, outline="red", width=2)
        draw.text((box[0], max(0, box[1] - 14)), f"pred {pred['confidence']:.2f}", fill="red")
    draw.rectangle(target_box, outline="yellow", width=5)
    draw.text((target_box[0], max(0, target_box[1] - 28)), f"GT {status}", fill="yellow")
    image.save(output_path)


def main():
    global IOU_THRESHOLD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/navigation"))
    parser.add_argument("--model", type=Path, default=Path("runs/detect/runs/detect/yolo26n_navigation_baseline/weights/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/experiment_02"))
    parser.add_argument("--confidence", type=float, default=CONFIDENCE)
    parser.add_argument("--iou", type=float, default=IOU_THRESHOLD)
    args = parser.parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.model}")
    if not 0 <= args.confidence <= 1 or not 0 <= args.iou <= 1:
        parser.error("confidence and IoU thresholds must be between 0 and 1")
    IOU_THRESHOLD = args.iou
    args.output.mkdir(parents=True, exist_ok=True)

    train_rows = collect_split(args.dataset, "train")
    val_rows = collect_split(args.dataset, "val")
    distribution = size_comparison(train_rows, val_rows)
    distribution.to_csv(args.output / "cone_size_distribution.csv", index=False)

    model = YOLO(args.model)
    val_images = args.dataset / "val/images"
    val_labels = args.dataset / "val/labels"
    rows, counts = [], {"matched": 0, "partial": 0, "miss": 0}
    examples = {"miss": 0, "partial": 0}
    viz_dir = args.output / "missed_cones"
    viz_dir.mkdir(exist_ok=True)

    for image_path in sorted(p for p in val_images.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
        with Image.open(image_path) as image:
            gt_boxes = read_cones(val_labels / f"{image_path.stem}.txt", image.size)
        if not gt_boxes:
            continue
        result = model.predict(source=image_path, imgsz=IMAGE_SIZE, conf=args.confidence, verbose=False)[0]
        predictions = []
        if result.boxes is not None:
            for box, cls, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                if int(cls) == CLASS_ID:
                    predictions.append({"box": box.tolist(), "confidence": float(conf)})
        matches = match_cones(gt_boxes, predictions)
        for gi, gt_box in enumerate(gt_boxes):
            candidates = [(iou(gt_box, pred["box"]), pred["confidence"]) for pred in predictions]
            best_iou, best_conf = max(candidates, default=(float("nan"), float("nan")), key=lambda x: x[0])
            if gi not in matches:
                status = "miss"
            else:
                _, overlap = matches[gi]
                status = "matched" if overlap >= GOOD_IOU else "partial"
                best_iou = overlap
                best_conf = predictions[matches[gi][0]]["confidence"]
            counts[status] += 1
            width, height = gt_box[2] - gt_box[0], gt_box[3] - gt_box[1]
            rows.append({"image": image_path.name, "status": status, "best_iou": best_iou,
                         "candidate_confidence": best_conf, "height_px": height,
                         "area_px": width * height})
            if status in examples:
                index = examples[status]
                draw_case(image_path, gt_boxes, predictions, gt_box, status,
                          viz_dir / f"{status}_{index:04d}_{image_path.stem}.jpg")
                examples[status] += 1

    objects = pd.DataFrame(rows)
    objects.to_csv(args.output / "cone_detection_details.csv", index=False)
    confidence_summary = objects.groupby("status").agg(
        object_count=("status", "size"), mean_candidate_confidence=("candidate_confidence", "mean"),
        median_candidate_confidence=("candidate_confidence", "median"),
    ).reindex(["matched", "partial", "miss"])
    confidence_summary.to_csv(args.output / "cone_confidence_summary.csv")

    for metric, title, filename in (("height_px", "Cone recall by GT height", "cone_recall_by_height.png"),
                                    ("area_px", "Cone recall by GT area", "cone_recall_by_area.png")):
        bins, labels = (HEIGHT_EDGES, HEIGHT_LABELS) if metric == "height_px" else (AREA_EDGES, AREA_LABELS)
        objects["size_bin"] = pd.cut(objects[metric], bins, labels=labels, right=False)
        group = objects.groupby("size_bin", observed=False).agg(total=("status", "size"),
                    detected=("status", lambda s: s.isin(["matched", "partial"]).sum()))
        group["recall"] = group["detected"] / group["total"].replace(0, float("nan"))
        ax = group["recall"].plot(kind="bar", ylim=(0, 1), title=title, ylabel="Recall", xlabel=metric)
        ax.figure.tight_layout()
        ax.figure.savefig(args.output / filename, dpi=160)
        plt.close(ax.figure)

    plt.figure(figsize=(9, 5))
    for split in ("train", "val"):
        s = distribution[(distribution.measurement == "height_px") & (distribution.split == split)]
        plt.plot(s["bin"], s["percentage_of_split_cones"], marker="o", label=split)
    plt.ylabel("Percent of cone instances")
    plt.xlabel("GT height bin")
    plt.title("Train–validation cone height distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output / "train_val_cone_height_distribution.png", dpi=160)
    plt.close()

    print("Experiment 02 — Cone size and detection analysis")
    print(f"Thresholds: confidence={args.confidence:.2f}, match IoU={IOU_THRESHOLD:.2f}, good localization IoU={GOOD_IOU:.2f}")
    print(f"GT cones: train={len(train_rows)}, val={len(val_rows)}")
    print("\n1. Detection status counts (expected from prior run: 336 misses, 97 partials):")
    print(pd.Series(counts).to_string())
    print("\n2. Train/validation cone size distribution (% within each split):")
    print(distribution.to_string(index=False))
    print("\n3. Visualization files:")
    print(f"Misses annotated: {examples['miss']}; partials annotated: {examples['partial']} (GT green; predictions red; target GT yellow).")
    print(viz_dir.resolve())
    print("\n4. Confidence by status:")
    print(confidence_summary.round(3).to_string())
    print(f"\nAll outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
