from pathlib import Path

from ultralytics import YOLO


MODEL_PATH = Path(
    "runs/detect/runs/detect/"
    "yolo26n_navigation_baseline/weights/best.pt"
)

IMAGE_SIZE = 640


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = YOLO(MODEL_PATH)

    model.export(
        format="engine",
        imgsz=IMAGE_SIZE,
        device=0,
        quantize=16,
        workspace=2,
    )


if __name__ == "__main__":
    main()