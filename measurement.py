"""
measurement.py
---------------
Stage 3: Metric Scale Calibration.

Converts pixel-space YOLO masks into real-world measurements (mm / cm / m^2)
using Ground Sampling Distance (GSD) and medial-axis skeletonization.
Pure OpenCV + scikit-image - no paid services.

GSD formula (drone photogrammetry standard):
    GSD (cm/pixel) = (sensor_width_mm * altitude_m * 100) /
                      (focal_length_mm * image_width_px)

For handheld phone photos without altitude data, pass a manual
`known_reference_mm_per_pixel` (e.g. from a checkerboard/ArUco marker
placed near the defect during capture) instead.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize


@dataclass
class GSDParams:
    sensor_width_mm: float
    focal_length_mm: float
    image_width_px: int
    altitude_m: float | None = None
    known_reference_mm_per_pixel: float | None = None

    def mm_per_pixel(self) -> float:
        if self.known_reference_mm_per_pixel is not None:
            return self.known_reference_mm_per_pixel
        if self.altitude_m is None:
            raise ValueError("Provide either altitude_m (drone) or "
                              "known_reference_mm_per_pixel (handheld).")
        gsd_cm_per_px = (self.sensor_width_mm * self.altitude_m * 100) / (
            self.focal_length_mm * self.image_width_px
        )
        return gsd_cm_per_px * 10  # cm -> mm


def crack_width_and_length(mask: np.ndarray, gsd: GSDParams) -> dict:
    """
    Measures crack width (max & mean, mm) and length (cm) from a binary mask
    using medial-axis skeletonization: the skeleton gives the crack's
    centerline (length), and the perpendicular distance-transform at each
    skeleton pixel gives the local width.
    """
    binary = (mask > 0.5).astype(np.uint8)
    if binary.sum() == 0:
        return {"length_cm": 0.0, "max_width_mm": 0.0, "mean_width_mm": 0.0}

    mm_per_px = gsd.mm_per_pixel()

    skeleton = skeletonize(binary).astype(np.uint8)
    length_px = int(skeleton.sum())
    length_cm = (length_px * mm_per_px) / 10

    dist_transform = cv2.distanceTransform(binary * 255, cv2.DIST_L2, 5)
    widths_px = dist_transform[skeleton > 0] * 2  # distance-to-edge * 2 = local width
    if widths_px.size == 0:
        return {"length_cm": round(length_cm, 2), "max_width_mm": 0.0, "mean_width_mm": 0.0}

    return {
        "length_cm": round(length_cm, 2),
        "max_width_mm": round(float(widths_px.max()) * mm_per_px, 3),
        "mean_width_mm": round(float(widths_px.mean()) * mm_per_px, 3),
    }


def spall_area(mask: np.ndarray, gsd: GSDParams) -> float:
    """Real-world surface area (m^2) of a spalling/damage mask."""
    binary = (mask > 0.5).astype(np.uint8)
    mm_per_px = gsd.mm_per_pixel()
    area_mm2 = binary.sum() * (mm_per_px ** 2)
    return round(area_mm2 / 1_000_000, 4)  # mm^2 -> m^2


def check_is456_limit(max_width_mm: float, limit_mm: float = 0.3) -> dict:
    """IS 456 permissible crack width check (default 0.3mm for normal exposure)."""
    return {
        "measured_mm": max_width_mm,
        "limit_mm": limit_mm,
        "exceeds_limit": max_width_mm > limit_mm,
        "severity": "CRITICAL" if max_width_mm > limit_mm * 2
        else ("HIGH" if max_width_mm > limit_mm else "LOW"),
    }
