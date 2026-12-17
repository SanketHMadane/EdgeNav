from pathlib import Path

import cv2
from ultralytics import YOLO

from src.distance import (
    CameraConfig,
    estimate_distance_for_class,
    focal_length_from_fov,
)
# Paths

MODEL_PATH = Path(
    "runs/detect/"
    "yolo26n_navigation_baseline/weights/best.pt"
)

IMAGE_DIR = Path(
    "data/processed/navigation/val/images"
)

LABEL_DIR = Path(
    "data/processed/navigation/val/labels"
)

OUTPUT_DIR = Path(
    "results/distance_demo"
)



# Inference configuration

DEVICE = 0
IMAGE_SIZE = 640
CONFIDENCE = 0.25

# Assumed horizontal field of view of the demo camera.
# Replace this with the actual calibrated FOV later.
HORIZONTAL_FOV_DEG = 70.0



# Approximate physical object heights

OBJECT_HEIGHTS = {
    "cone": 0.30,
    "stop_sign": 0.75,
    "person": 1.70,
}


# Select representative images

def select_demo_images(max_per_class=7):
    """
    Select validation images containing our target classes.

    We use the processed YOLO labels:
        0 = cone
        1 = stop_sign
        2 = person
    """

    selected = {
        0: [],
        1: [],
        2: [],
    }

    for label_path in sorted(LABEL_DIR.glob("*.txt")):

        with label_path.open() as f:
            classes_in_image = set()

            for line in f:
                parts = line.strip().split()

                if len(parts) != 5:
                    continue

                class_id = int(parts[0])

                if class_id in selected:
                    classes_in_image.add(class_id)

        image_path = None

        for extension in [".jpg", ".jpeg", ".png"]:
            candidate = IMAGE_DIR / f"{label_path.stem}{extension}"

            if candidate.exists():
                image_path = candidate
                break

        if image_path is None:
            continue

        for class_id in classes_in_image:
            if len(selected[class_id]) < max_per_class:
                selected[class_id].append(image_path)

    # Remove duplicates while keeping order.
    result = []

    for image_list in selected.values():
        for image_path in image_list:
            if image_path not in result:
                result.append(image_path)

    return result



# Drawing

def draw_detection(image, bbox, label):
    x1, y1, x2, y2 = map(int, bbox)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2,
    )

    cv2.putText(
        image,
        label,
        (x1, max(25, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


# Main

def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model = YOLO(MODEL_PATH)

    image_paths = select_demo_images(
        max_per_class=7
    )

    print(
        f"Selected {len(image_paths)} representative images."
    )

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            print(
                f"Warning: could not read {image_path.name}"
            )
            continue


        # Use ACTUAL image dimensions

        image_height, image_width = image.shape[:2]

        focal_length = focal_length_from_fov(
            image_width,
            HORIZONTAL_FOV_DEG,
        )

        camera = CameraConfig(
            focal_length_px=focal_length
        )


        # Detection

        results = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device=DEVICE,
            verbose=False,
        )

        result = results[0]

        if result.boxes is None:
            continue

        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()

        # Distance estimation

        for bbox, cls, confidence in zip(
            boxes,
            classes,
            confidences,
        ):

            class_id = int(cls)
            class_name = model.names[class_id]

            if class_name not in OBJECT_HEIGHTS:
                continue

            bbox_tuple = tuple(float(coordinate) for coordinate in bbox)

            try:
                distance = estimate_distance_for_class(
                    bbox=bbox_tuple,
                    class_name=class_name,
                    camera=camera,
                    object_heights=OBJECT_HEIGHTS,
                )
            except ValueError as exc:
                print(
                    f"Warning: skipping invalid detection in "
                    f"{image_path.name} ({class_name}, "
                    f"bbox={bbox_tuple}): {exc}"
                )
                continue

            label = (
                f"{class_name} | "
                f"{distance:.2f} m | "
                f"{confidence:.2f}"
            )

            draw_detection(
                image,
                bbox,
                label,
            )

            print(
                f"{image_path.name}: "
                f"{class_name:10} "
                f"{distance:6.2f} m "
                f"conf={confidence:.2f}"
            )

        # Save

        output_path = OUTPUT_DIR / image_path.name

        cv2.imwrite(
            str(output_path),
            image,
        )

    print("\nResults saved to:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
