from ultralytics import YOLO


MODEL_PATH = "weights/yolo26n.pt"
DATASET_CONFIG = "data/processed/navigation/data.yaml"

EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 16
DEVICE = 0
WORKERS = 4
PATIENCE = 10

PROJECT = "runs/detect"
EXPERIMENT_NAME = "yolo26n_navigation_baseline"


def main():
    model = YOLO(MODEL_PATH)

    model.train(
        data=DATASET_CONFIG,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=WORKERS,
        patience=PATIENCE,
        project=PROJECT,
        name=EXPERIMENT_NAME,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
