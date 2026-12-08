"""Image I/O, scaling and drawing helpers shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ScaledImage:
    """An image downscaled for model inference, plus the factor to map
    coordinates computed on it back to the original full-resolution image."""

    original_bgr: np.ndarray
    small_rgb: np.ndarray
    scale: float  # multiply small-image coords by this to get original coords

    @property
    def original_rgb(self) -> np.ndarray:
        return cv2.cvtColor(self.original_bgr, cv2.COLOR_BGR2RGB)

    def box_to_original(self, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = box
        h, w = self.original_bgr.shape[:2]
        return (
            max(0, int(round(x0 * self.scale))),
            max(0, int(round(y0 * self.scale))),
            min(w, int(round(x1 * self.scale))),
            min(h, int(round(y1 * self.scale))),
        )

    def box_to_small(self, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Inverse of ``box_to_original``: map a full-resolution box into
        this instance's own small-image coordinate space."""
        x0, y0, x1, y1 = box
        h, w = self.small_rgb.shape[:2]
        return (
            max(0, int(round(x0 / self.scale))),
            max(0, int(round(y0 / self.scale))),
            min(w, int(round(x1 / self.scale))),
            min(h, int(round(y1 / self.scale))),
        )


def load_scaled_from_bgr(bgr: np.ndarray, long_edge: int) -> ScaledImage:
    """Like ``load_scaled``, but from an already-loaded BGR array -- used
    to produce a *second*, differently-sized downscale of the same source
    photo for a stage that needs a different working resolution than the
    rest of the pipeline (see ``config.GROUNDING_DINO_LONG_EDGE``)."""
    h, w = bgr.shape[:2]
    scale = max(h, w) / long_edge
    scale = max(scale, 1.0)  # never upscale
    small_w, small_h = int(round(w / scale)), int(round(h / scale))
    small_bgr = cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
    return ScaledImage(original_bgr=bgr, small_rgb=small_rgb, scale=scale)


def load_scaled(path: str, long_edge: int = 1024) -> ScaledImage:
    """Load an image and produce a downscaled RGB copy for model inference.

    Keeping model inference at a modest resolution (rather than the native
    3840x2160 capture resolution) is what keeps the segmentation stage's
    memory footprint bounded; see ``config.SEGMENTATION_LONG_EDGE``.
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return load_scaled_from_bgr(bgr, long_edge)


def crop_box(image_bgr: np.ndarray, box: tuple[int, int, int, int], pad_frac: float = 0.0) -> np.ndarray:
    crop, _ = crop_box_with_offset(image_bgr, box, pad_frac)
    return crop


def crop_box_with_offset(
    image_bgr: np.ndarray, box: tuple[int, int, int, int], pad_frac: float = 0.0
) -> tuple[np.ndarray, tuple[int, int]]:
    """Like ``crop_box``, but also returns the crop's (x, y) origin in the
    source image -- needed to map anything found within the crop (a
    barcode quad, say) back to full-image coordinates."""
    x0, y0, x1, y1 = box
    h, w = image_bgr.shape[:2]
    if pad_frac:
        pw = int((x1 - x0) * pad_frac)
        ph = int((y1 - y0) * pad_frac)
        x0, y0, x1, y1 = x0 - pw, y0 - ph, x1 + pw, y1 + ph
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    return image_bgr[y0:y1, x0:x1].copy(), (x0, y0)


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

_BOX_COLOR = (46, 204, 113)       # green (BGR)
_BARCODE_COLOR = (66, 133, 244)   # orange-blue (BGR)
_ARROW_COLOR = (0, 0, 255)        # red (BGR)
_TEXT_COLOR = (255, 255, 255)


def _put_label(img: np.ndarray, text: str, org: tuple[int, int], color, scale: float = 0.8, thickness: int = 2) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    y = max(y, th + baseline + 4)
    cv2.rectangle(img, (x - 2, y - th - baseline - 4), (x + tw + 2, y + baseline), color, -1)
    cv2.putText(img, text, (x, y - baseline), font, scale, _TEXT_COLOR, thickness, cv2.LINE_AA)


def draw_detection_box(img: np.ndarray, box: tuple[int, int, int, int], label: str | None = None,
                        color=_BOX_COLOR, thickness: int = 4) -> None:
    x0, y0, x1, y1 = box
    cv2.rectangle(img, (x0, y0), (x1, y1), color, thickness)
    if label:
        _put_label(img, label, (x0, y0), color)


def draw_barcode_overlay(img: np.ndarray, quad: np.ndarray, value: str) -> None:
    """Draw a barcode's quadrilateral outline and decoded value."""
    pts = quad.astype(int).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], isClosed=True, color=_BARCODE_COLOR, thickness=3, lineType=cv2.LINE_AA)
    x0, y0 = quad[:, 0].min(), quad[:, 1].min()
    _put_label(img, value, (int(x0), int(y0)), _BARCODE_COLOR, scale=0.9)


def draw_normal_arrow(img: np.ndarray, origin_2d: tuple[float, float], tip_2d: tuple[float, float],
                       shaft_width: int | None = None) -> None:
    if shaft_width is None:
        shaft_width = max(3, int(round(0.004 * max(img.shape[:2]))))
    o = (int(round(origin_2d[0])), int(round(origin_2d[1])))
    t = (int(round(tip_2d[0])), int(round(tip_2d[1])))
    cv2.circle(img, o, shaft_width + 2, _ARROW_COLOR, -1, lineType=cv2.LINE_AA)
    cv2.arrowedLine(img, o, t, _ARROW_COLOR, shaft_width, line_type=cv2.LINE_AA, tipLength=0.3)
