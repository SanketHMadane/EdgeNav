from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO



# Configuration

MODEL_PATH = Path(
    "runs/detect/runs/detect/"
    "yolo26n_navigation_baseline/weights/best.pt"
)

DATASET_ROOT = Path("data/processed/navigation")
VAL_IMAGES = DATASET_ROOT / "val/images"
VAL_LABELS = DATASET_ROOT / "val/labels"

OUTPUT_ROOT = Path("results/cone_analysis")

DEVICE = 0
IMAGE_SIZE = 640

# Use a low confidence threshold during analysis.
# This lets us see predictions that the normal
# inference threshold of 0.25 may have discarded.
CONF_THRESHOLD = 0.05

GOOD_IOU = 0.50
PARTIAL_IOU = 0.20

MAX_EXAMPLES = 15



# IoU

def calculate_iou(box_a, box_b):
    """
    Calculate IoU between two boxes.

    Boxes are:
    [x1, y1, x2, y2]
    """

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])

    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection_width = max(0.0, x2 - x1)
    intersection_height = max(0.0, y2 - y1)

    intersection = intersection_width * intersection_height

    area_a = max(0.0, box_a[2] - box_a[0]) * max(
        0.0, box_a[3] - box_a[1]
    )

    area_b = max(0.0, box_b[2] - box_b[0]) * max(
        0.0, box_b[3] - box_b[1]
    )

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union



# Ground-truth loading

def load_cone_boxes(label_path, image_width, image_height):
    """
    Load only cone annotations (class 0).

    YOLO format:
    class x_center y_center width height

    Coordinates are normalized.
    """

    boxes = []

    if not label_path.exists():
        return boxes

    with label_path.open() as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) != 5:
                continue

            cls = int(parts[0])

            # Our processed dataset:
            # 0 = cone
            if cls != 0:
                continue

            x_center = float(parts[1]) * image_width
            y_center = float(parts[2]) * image_height
            width = float(parts[3]) * image_width
            height = float(parts[4]) * image_height

            x1 = x_center - width / 2
            y1 = y_center - height / 2
            x2 = x_center + width / 2
            y2 = y_center + height / 2

            boxes.append([x1, y1, x2, y2])

    return boxes



# Draw analysis examples

def save_example(
    image_path,
    gt_boxes,
    pred_boxes,
    output_path,
):
    """
    Draw:
    RED  = ground-truth cones
    BLUE = predicted cones
    """

    image = Image.open(image_path).convert("RGB")

    draw = ImageDraw.Draw(image)

    for box in gt_boxes:
        draw.rectangle(box, outline="red", width=4)
        draw.text(
            (box[0], max(0, box[1] - 15)),
            "GT cone",
            fill="red",
        )

    for box, confidence in pred_boxes:
        draw.rectangle(box, outline="blue", width=4)
        draw.text(
            (box[0], box[1]),
            f"Pred {confidence:.2f}",
            fill="blue",
        )

    image.save(output_path)



# Main analysis


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    model = YOLO(MODEL_PATH)

    statistics = Counter()

    failure_records = []

    miss_examples = 0
    localization_examples = 0
    low_conf_examples = 0

    image_paths = sorted(
        p for p in VAL_IMAGES.iterdir()
        if p.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
        }
    )

    print(f"Analyzing {len(image_paths)} validation images...")

    for index, image_path in enumerate(image_paths, start=1):

        image = Image.open(image_path)
        image_width, image_height = image.size

        label_path = VAL_LABELS / f"{image_path.stem}.txt"

        gt_boxes = load_cone_boxes(
            label_path,
            image_width,
            image_height,
        )

        # No cones in this image.
        if not gt_boxes:
            continue

        results = model.predict(
            source=image_path,
            imgsz=IMAGE_SIZE,
            conf=CONF_THRESHOLD,
            device=DEVICE,
            verbose=False,
        )

        result = results[0]

        predicted_boxes = []

        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()

            for box, cls, confidence in zip(
                boxes,
                classes,
                confidences,
            ):

                # Only cone predictions.
                if int(cls) != 0:
                    continue

                predicted_boxes.append(
                    (
                        box.tolist(),
                        float(confidence),
                    )
                )


        # Greedy one-to-one matching


        pairs = []

        for gt_index, gt_box in enumerate(gt_boxes):

            for pred_index, (pred_box, confidence) in enumerate(
                predicted_boxes
            ):

                iou = calculate_iou(
                    gt_box,
                    pred_box,
                )

                pairs.append(
                    (
                        iou,
                        gt_index,
                        pred_index,
                        confidence,
                    )
                )

        pairs.sort(
            key=lambda x: x[0],
            reverse=True,
        )

        matched_gt = set()
        matched_pred = set()

        matches = []

        for iou, gt_index, pred_index, confidence in pairs:

            if gt_index in matched_gt:
                continue

            if pred_index in matched_pred:
                continue

            if iou < PARTIAL_IOU:
                break

            matched_gt.add(gt_index)
            matched_pred.add(pred_index)

            matches.append(
                (
                    gt_index,
                    pred_index,
                    iou,
                    confidence,
                )
            )


        # Analyze each ground-truth cone


        for gt_index, gt_box in enumerate(gt_boxes):

            # Ground-truth box size.
            gt_width = gt_box[2] - gt_box[0]
            gt_height = gt_box[3] - gt_box[1]

            best_iou = 0.0
            best_confidence = 0.0
            best_prediction = None

            # Find highest-IoU prediction regardless of matching.
            for pred_box, confidence in predicted_boxes:

                iou = calculate_iou(
                    gt_box,
                    pred_box,
                )

                if iou > best_iou:
                    best_iou = iou
                    best_confidence = confidence
                    best_prediction = pred_box

            # Determine failure type.
            if best_iou >= GOOD_IOU:

                category = "detected"

            elif (
                best_iou >= PARTIAL_IOU
                and best_confidence < 0.25
            ):

                category = "low_confidence"

            elif best_iou >= PARTIAL_IOU:

                category = "localization"

            else:

                category = "miss"

            statistics[category] += 1

            failure_records.append(
                {
                    "image": image_path.name,
                    "category": category,
                    "iou": best_iou,
                    "confidence": best_confidence,
                    "width_px": gt_width,
                    "height_px": gt_height,
                }
            )


            # Save failure examples
            

            if (
                category == "miss"
                and miss_examples < MAX_EXAMPLES
            ):

                output_path = (
                    OUTPUT_ROOT
                    / f"miss_{miss_examples:02d}_"
                    f"{image_path.name}"
                )

                save_example(
                    image_path,
                    gt_boxes,
                    predicted_boxes,
                    output_path,
                )

                miss_examples += 1

            elif (
                category == "localization"
                and localization_examples < MAX_EXAMPLES
            ):

                output_path = (
                    OUTPUT_ROOT
                    / f"localization_"
                    f"{localization_examples:02d}_"
                    f"{image_path.name}"
                )

                save_example(
                    image_path,
                    gt_boxes,
                    predicted_boxes,
                    output_path,
                )

                localization_examples += 1

            elif (
                category == "low_confidence"
                and low_conf_examples < MAX_EXAMPLES
            ):

                output_path = (
                    OUTPUT_ROOT
                    / f"low_confidence_"
                    f"{low_conf_examples:02d}_"
                    f"{image_path.name}"
                )

                save_example(
                    image_path,
                    gt_boxes,
                    predicted_boxes,
                    output_path,
                )

                low_conf_examples += 1

        if index % 100 == 0:
            print(
                f"Processed {index}/{len(image_paths)} images"
            )


    # Save CSV report


    report_path = OUTPUT_ROOT / "cone_failure_report.csv"

    with report_path.open("w") as f:

        f.write(
            "image,category,iou,confidence,"
            "width_px,height_px\n"
        )

        for record in failure_records:

            f.write(
                f"{record['image']},"
                f"{record['category']},"
                f"{record['iou']:.4f},"
                f"{record['confidence']:.4f},"
                f"{record['width_px']:.2f},"
                f"{record['height_px']:.2f}\n"
            )


    # Summary

    total = sum(statistics.values())

    print("\n" + "=" * 60)
    print("CONE FAILURE ANALYSIS")
    print("=" * 60)

    print(f"Ground-truth cones analyzed: {total}")

    for category in [
        "detected",
        "localization",
        "low_confidence",
        "miss",
    ]:

        count = statistics[category]

        percentage = (
            100 * count / total
            if total > 0
            else 0
        )

        print(
            f"{category:16} : "
            f"{count:4d} "
            f"({percentage:5.1f}%)"
        )

    print("\nResults saved to:")
    print(OUTPUT_ROOT.resolve())


if __name__ == "__main__":
    main()