## Author

**Sanket Hemant Madane**

## Contact

- **Name:** Sanket Hemant Madane
- **Phone:** 7020652543
- **Email:** madanesanket1@gmail.com
# EdgeNav

## Vision-Based Perception for Edge Robotics

EdgeNav is a lightweight computer-vision pipeline designed for
robotics navigation. It detects navigation-relevant objects,
estimates approximate distance using camera geometry, and evaluates
inference efficiency on CPU and GPU hardware.

## Pipeline

Input Image / Camera Frame --> YOLO26n Object Detection --> Cone / Stop Sign / Person --> Geometric Distance Estimation --> Distance Annotation

## Object Classes

The project uses three navigation-relevant classes selected from
the available dataset:

- Cone
- Stop Sign
- Person

Class mapping:

0 → cone
1 → stop_sign
2 → person

## Dataset

The original golfv3 dataset is kept unchanged under:

data/raw/golfv3/

A filtered three-class dataset is generated under:

data/processed/navigation/

Run:

```bash
python scripts/prepare_dataset.py
