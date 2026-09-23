from src.distance import (
    CameraConfig,
    focal_length_from_fov,
    estimate_distance,
)


def main():
    image_width = 1280
    horizontal_fov = 70.0

    focal_length = focal_length_from_fov(
        image_width,
        horizontal_fov,
    )

    camera = CameraConfig(
        focal_length_px=focal_length
    )

    # Example:
    # cone height = 0.30 m
    # bbox height = 100 px
    bbox = (400, 200, 500, 300)

    distance = estimate_distance(
        bbox=bbox,
        object_height_m=0.30,
        camera=camera,
    )

    print(f"Estimated focal length: {focal_length:.2f} px")
    print(f"Estimated distance: {distance:.2f} m")


if __name__ == "__main__":
    main()