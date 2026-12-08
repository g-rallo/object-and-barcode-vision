"""Surface normal vector estimation from a barcode's perspective distortion.

Method: a Code128 label is a real-world planar rectangle. A perfectly
fronto-parallel photo of it would show a perfect rectangle; any deviation
from that in the image -- the quadrilateral's corners -- encodes the
label's 3D tilt relative to the camera. This is the classic planar-pose
(PnP) formulation used for e.g. ArUco/checkerboard pose estimation: assume
a camera intrinsics model, place the label's four corners at a nominal
flat rectangle in an object-local frame (centered at the origin, lying in
the object's own XY plane with +Z as its own surface normal), solve for
the rotation that explains the quad's observed image projection, and read
the normal off as the object Z axis rotated into camera coordinates.

No camera calibration is provided with these photos (confirmed: no EXIF
focal length on any of the 8 images), so a generic pinhole model is
assumed -- principal point at the image center, focal length a fraction of
the image's long edge, typical of phone/webcam cameras. This is a
documented approximation: it recovers the normal's *direction* reliably
(the dominant effect is the quad's aspect-ratio/skew distortion, which
is only weakly sensitive to the exact focal length guess) but not a
metrically exact angle. See the README's design-decisions section.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SurfaceNormal:
    normal_cam: np.ndarray    # (3,) unit vector in camera coordinates
    center_2d: tuple[float, float]
    rotation: np.ndarray       # (3, 3)


def _camera_intrinsics(image_shape: tuple[int, int], fov_fudge: float = 1.0) -> np.ndarray:
    h, w = image_shape[:2]
    focal = fov_fudge * max(h, w)
    cx, cy = w / 2.0, h / 2.0
    return np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]], dtype=np.float64)


def estimate_normal(quad: np.ndarray, image_shape: tuple[int, int]) -> SurfaceNormal | None:
    """Estimate a barcode label's outward surface normal from its
    quadrilateral corners (TL, TR, BR, BL) in full-image pixel coordinates.
    """
    tl, tr, br, bl = quad.astype(np.float64)
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0
    if width <= 1 or height <= 1:
        return None
    hw, hh = width / 2.0, height / 2.0

    object_points = np.array(
        [[-hw, -hh, 0], [hw, -hh, 0], [hw, hh, 0], [-hw, hh, 0]], dtype=np.float64
    )
    image_points = np.array([tl, tr, br, bl], dtype=np.float64)
    K = _camera_intrinsics(image_shape)

    ok, rvec, tvec = cv2.solvePnP(
        object_points, image_points, K, None, flags=cv2.SOLVEPNP_IPPE
    )
    if not ok:
        return None

    R, _ = cv2.Rodrigues(rvec)
    normal_cam = R @ np.array([0.0, 0.0, 1.0])
    if normal_cam[2] > 0:
        # The label should face back toward the camera (negative Z in a
        # camera frame looking down +Z); flip if solvePnP picked the
        # opposite (physically equivalent, since a flat rectangle doesn't
        # disambiguate which face it is from geometry alone) interpretation.
        normal_cam = -normal_cam
        R = R @ np.diag([1.0, -1.0, -1.0])

    center = image_points.mean(axis=0)
    return SurfaceNormal(normal_cam=normal_cam, center_2d=(float(center[0]), float(center[1])), rotation=R)


def project_arrow(
    normal: SurfaceNormal, image_shape: tuple[int, int], length_px: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Project a 3D arrow of the given on-image length along the normal
    direction, anchored at the barcode's center, back into 2D for overlay."""
    K = _camera_intrinsics(image_shape)
    cx, cy = normal.center_2d
    depth = K[0, 0] * 3.0  # arbitrary but consistent working depth
    origin_3d = np.array([(cx - K[0, 2]) * depth / K[0, 0], (cy - K[1, 2]) * depth / K[1, 1], depth])
    tip_3d = origin_3d + normal.normal_cam * length_px

    def project(p):
        x, y, z = p
        u = K[0, 0] * x / z + K[0, 2]
        v = K[1, 1] * y / z + K[1, 2]
        return (u, v)

    return project(origin_3d), project(tip_3d)
