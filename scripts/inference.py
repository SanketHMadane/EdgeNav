from pathlib import Path

from ultralytics import YOLO


MODEL_PATH = Path(
    "runs/detect/runs/detect/"
    "yolo26n_navigation_baseline/weights/best.pt"
)

SOURCE = Path("data/processed/navigation/val/images")

DEVICE = 0
IMAGE_SIZE = 640
CONFIDENCE = 0.25

PROJECT = "detect"
EXPERIMENT_NAME = "baseline_inference"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Source not found: {SOURCE}"
        )

    model = YOLO(MODEL_PATH)

    model.predict(
        source=SOURCE,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        device=DEVICE,
        save=True,
        save_conf=True,
        project=PROJECT,
        name=EXPERIMENT_NAME,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()