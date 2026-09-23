import time
from pathlib import Path

import torch
from ultralytics import YOLO


MODEL_PATH = Path(
    "runs/detect/runs/detect/"
    "yolo26n_navigation_baseline/weights/best.pt"
)

IMAGE_DIR = Path(
    "data/processed/navigation/val/images"
)

IMAGE_SIZE = 640
CONFIDENCE = 0.25

WARMUP_RUNS = 20
BENCHMARK_RUNS = 100


def benchmark(device, half=False):
    print(f"\nBenchmarking: device={device}, half={half}")

    model = YOLO(MODEL_PATH)

    # Select a fixed set of images.
    image_paths = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )[:20]

    # Warm-up.
    for _ in range(WARMUP_RUNS):
        model.predict(
            source=image_paths[0],
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device=device,
            quantize=16 if half else None,
            verbose=False,
        )

    if device == 0:
        torch.cuda.synchronize()

    start = time.perf_counter()

    for i in range(BENCHMARK_RUNS):
        image_path = image_paths[i % len(image_paths)]

        model.predict(
            source=image_path,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device=device,
            quantize=16 if half else None,
            verbose=False,
        )

    if device == 0:
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    latency_ms = (elapsed / BENCHMARK_RUNS) * 1000
    fps = BENCHMARK_RUNS / elapsed

    print(f"Total time : {elapsed:.3f} s")
    print(f"Latency    : {latency_ms:.2f} ms/image")
    print(f"FPS        : {fps:.2f}")


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    # CPU FP32
    benchmark("cpu", half=False)

    # GPU FP32
    benchmark(0, half=False)

    # GPU FP16
    benchmark(0, half=True)


if __name__ == "__main__":
    main()