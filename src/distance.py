from dataclasses import dataclass
from typing import Dict, Tuple
import math

@dataclass
class CameraConfig:
    """
    Camera parameters used for monocular distance estimation.

    focal_length_px:
        Focal length expressed in pixels.
    """

    focal_length_px: float


# Approximate physical heights.
#
# These are configuration defaults, not universal truths.
# They should be calibrated/adjusted for the actual deployment
# scenario and object definitions.
DEFAULT_OBJECT_HEIGHTS: Dict[str, float] = {
    "cone": 0.30,
    "stop_sign": 0.75,
    "person": 1.70,
}


def estimate_distance(
    bbox: Tuple[float, float, float, float],
    object_height_m: float,
    camera: CameraConfig,
) -> float:
    """
    Estimate distance using the pinhole camera model.

    Z = fH / h

    bbox:
        (x1, y1, x2, y2) in pixels.

    object_height_m:
        Assumed real-world object height in meters.

    camera:
        Camera configuration.

    Returns:
        Estimated distance in meters.
    """

    _, y1, _, y2 = bbox

    bbox_height_px = y2 - y1

    if bbox_height_px <= 0:
        raise ValueError("Bounding-box height must be positive.")

    if object_height_m <= 0:
        raise ValueError("Object height must be positive.")

    if camera.focal_length_px <= 0:
        raise ValueError("Focal length must be positive.")

    distance_m = (
        camera.focal_length_px * object_height_m
    ) / bbox_height_px

    return distance_m


def estimate_distance_for_class(
    bbox: Tuple[float, float, float, float],
    class_name: str,
    camera: CameraConfig,
    object_heights: Dict[str, float] | None = None,
) -> float:
    """
    Estimate distance using the configured physical height
    associated with the detected class.
    """

    if object_heights is None:
        object_heights = DEFAULT_OBJECT_HEIGHTS

    if class_name not in object_heights:
        raise KeyError(
            f"No physical height configured for class: {class_name}"
        )

    return estimate_distance(
        bbox=bbox,
        object_height_m=object_heights[class_name],
        camera=camera,
    )

#Another way to derive approx. focal length

def focal_length_from_fov(
    image_width_px: int,
    horizontal_fov_deg: float,
) -> float:
    """
    Estimate focal length in pixels from horizontal FOV.
    """

    if image_width_px <= 0:
        raise ValueError("Image width must be positive.")

    if not 0 < horizontal_fov_deg < 180:
        raise ValueError("FOV must be between 0 and 180 degrees.")

    fov_rad = math.radians(horizontal_fov_deg)

    return (
        image_width_px / 2
    ) / math.tan(fov_rad / 2)