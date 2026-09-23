# EdgeNav Benchmark

Hardware:
- NVIDIA GeForce RTX 4050 Laptop GPU
- CPU benchmark performed on system CPU

Input:
- 640 × 640
- YOLO26n custom 3-class detector
- 100 measured inference iterations
- 20 warm-up iterations

| Device | Precision | Latency (ms/image) | FPS |
|---|---|---:|---:|
| CPU | FP32 | 40.46 | 24.72 |
| RTX 4050 | FP32 | 5.42 | 184.48 |
| RTX 4050 | FP16 | 5.87 | 170.37 |

## Observation

GPU FP32 achieved approximately 7.5× the measured throughput
of CPU FP32 on the test platform.

FP16 was also evaluated, but in this PyTorch configuration it
was slightly slower than FP32. Therefore, FP16 was not selected
as the faster configuration for this benchmark.
