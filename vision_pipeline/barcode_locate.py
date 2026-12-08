"""Classical (non-learned) Code128 barcode region localization.

Standard "gradient-difference" barcode-finder technique: a 1D barcode has
many closely-spaced vertical edges and few horizontal ones, so the
difference between a horizontal and vertical Scharr gradient magnitude
lights up barcode regions specifically (not text, not smooth object
surfaces). Blur + threshold + a wide horizontal morphological close turns
that into one solid blob per barcode, which we then fit with both an
axis-aligned box and a tight quadrilateral (via contour approximation) --
the quadrilateral is what ``normals.py`` needs to read off the barcode's
perspective distortion.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class BarcodeCandidate:
    quad: np.ndarray       # (4, 2) float32, corners in order TL, TR, BR, BL
    bbox: tuple[int, int, int, int]
    score: float            # relative bar-pattern strength, for ranking


def _order_quad(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(-1, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _quad_degenerate(quad: np.ndarray, min_side_frac: float = 0.15) -> bool:
    side_lens = [np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)]
    if min(side_lens) < min_side_frac * max(side_lens):
        return True
    return not cv2.isContourConvex(quad.astype(np.int32).reshape(-1, 1, 2))


def _quad_from_contour(contour: np.ndarray) -> np.ndarray:
    rect_quad = _order_quad(cv2.boxPoints(cv2.minAreaRect(contour)))

    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for frac in (0.02, 0.03, 0.05, 0.08, 0.12):
        approx = cv2.approxPolyDP(hull, frac * peri, True)
        if len(approx) == 4:
            quad = _order_quad(approx)
            if not _quad_degenerate(quad):
                return quad
            break

    # The minimum-area rotated rectangle is always a well-formed
    # quadrilateral; prefer it whenever the polygon approximation above
    # didn't cleanly land on 4 well-separated, convex corners.
    return rect_quad


def _transition_score(crop_bgr: np.ndarray, quad: np.ndarray) -> float:
    """Count bar/space transitions along the candidate's long axis after
    rectifying it flat. A real barcode has dozens of alternations; a smooth
    object silhouette edge (which can otherwise look "edge-rich" to a raw
    gradient-magnitude score) has only a handful. This is a much more
    direct test of "is this actually a barcode" than gradient strength.
    """
    strip = rectify(crop_bgr, quad, out_height=40)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    profile = gray.mean(axis=0)  # collapse height -> 1D signal along the strip
    thresh = (profile.max() + profile.min()) / 2.0
    binary = profile > thresh
    transitions = int(np.count_nonzero(np.diff(binary.astype(np.int8)) != 0))
    return transitions


#: Morphological closing kernel width, as a fraction of the crop's own
#: width, tried at each scanning pass. A single fixed fraction turned out
#: to be brittle: whatever bridges the gaps between bars at one object's
#: scale either leaves another object's (smaller) barcode fragmented, or
#: over-merges into surrounding clutter. Trying several and keeping
#: whichever scale actually reads as bars (by transition count) is more
#: robust to an unknown, unseen object's scale than picking one fraction.
_CLOSE_WIDTH_FRACS = (0.04, 0.06, 0.09)


def _candidates_at_scale(
    crop_bgr: np.ndarray, grad_diff: np.ndarray, thresh: np.ndarray, width_frac: float,
    min_area_frac: float, max_area_frac: float, min_transitions: int,
) -> list[BarcodeCandidate]:
    h, w = thresh.shape
    img_area = h * w
    kw = max(15, int(w * width_frac)) | 1
    kh = max(5, int(h * 0.015)) | 1
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    closed = cv2.erode(closed, np.ones((3, 3), np.uint8), iterations=2)
    closed = cv2.dilate(closed, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area_frac * img_area or area > max_area_frac * img_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        long_side, short_side = max(bw, bh), max(1, min(bw, bh))
        aspect = long_side / short_side
        if aspect < 1.3 or aspect > 15:
            continue  # barcodes are elongated rectangles, not blobs or slivers
        if bw > 0.85 * w and bh > 0.85 * h:
            continue  # spans almost the whole crop -- an object-edge artifact, not a label

        # The fitted quad (perspective-aware) is usually the better one for
        # an eventual normal-vector estimate, but on a sparse/irregular
        # blob (e.g. a barcode split by an in-between highlight) its
        # convex-hull/minAreaRect fit can skew into a thin diagonal sliver
        # that badly undersamples the bars. The plain axis-aligned box is
        # a robust fallback -- score both and keep whichever one actually
        # reads as bars.
        fitted_quad = _quad_from_contour(c)
        axis_quad = np.array(
            [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], dtype=np.float32
        )
        fitted_score = _transition_score(crop_bgr, fitted_quad)
        axis_score = _transition_score(crop_bgr, axis_quad)
        if axis_score > fitted_score:
            quad, transitions = axis_quad, axis_score
        else:
            quad, transitions = fitted_quad, fitted_score
        if transitions < min_transitions:
            continue  # not enough bar/space alternation to plausibly be a barcode
        candidates.append(BarcodeCandidate(quad=quad, bbox=(x, y, x + bw, y + bh), score=float(transitions)))
    return candidates


def find_barcodes(
    crop_bgr: np.ndarray,
    min_area_frac: float = 0.004,
    max_area_frac: float = 0.5,
    max_candidates: int = 3,
    min_transitions: int = 14,
    dedup_iou: float = 0.3,
) -> list[BarcodeCandidate]:
    """Find candidate Code128 barcode regions within a (object-cropped) image."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    grad_diff = cv2.subtract(cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy))
    blurred = cv2.blur(grad_diff, (9, 9))
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    all_candidates: list[BarcodeCandidate] = []
    for width_frac in _CLOSE_WIDTH_FRACS:
        all_candidates.extend(
            _candidates_at_scale(
                crop_bgr, grad_diff, thresh, width_frac,
                min_area_frac, max_area_frac, min_transitions,
            )
        )

    # Different scales often rediscover the same barcode; keep the
    # highest-scoring one per overlapping region instead of all of them.
    all_candidates.sort(key=lambda c: c.score, reverse=True)
    deduped: list[BarcodeCandidate] = []
    for cand in all_candidates:
        if any(_iou(cand.bbox, kept.bbox) > dedup_iou for kept in deduped):
            continue
        deduped.append(cand)
    return deduped[:max_candidates]


def find_barcodes_robust(crop_bgr: np.ndarray, **kwargs) -> list[BarcodeCandidate]:
    """``find_barcodes``, with a fallback for objects whose detected box
    spans more than just the barcode's own sticker.

    A detected object's box can include a visually busy region alongside
    the barcode sticker -- a tool's metal head next to its labeled handle,
    say, both inside one Grounding-DINO/SAM box. The gradient/morphology
    localizer's closing step can then bridge the gap between the two and
    fold the small barcode blob into one large "the whole crop is
    edge-rich" region that doesn't itself read as bars (confirmed: in that
    case neither region scores above a handful of transitions). Splitting
    the crop into overlapping halves along its longer axis and re-trying
    isolates the sticker from the busier region it was sharing a crop
    with, without needing to carry sub-region boundaries through the rest
    of the pipeline.
    """
    found = find_barcodes(crop_bgr, **kwargs)
    if found:
        return found

    h, w = crop_bgr.shape[:2]
    tiles: list[tuple[np.ndarray, int, int]] = []  # (sub-crop, x_offset, y_offset)
    overlap = 0.15
    if h >= w:
        split = int(h * (0.5 + overlap / 2))
        tiles.append((crop_bgr[:split, :], 0, 0))
        tiles.append((crop_bgr[h - split:, :], 0, h - split))
    else:
        split = int(w * (0.5 + overlap / 2))
        tiles.append((crop_bgr[:, :split], 0, 0))
        tiles.append((crop_bgr[:, w - split:], w - split, 0))

    tiled_candidates: list[BarcodeCandidate] = []
    for tile, tx, ty in tiles:
        for cand in find_barcodes(tile, **kwargs):
            offset = np.array([tx, ty], dtype=np.float32)
            bx0, by0, bx1, by1 = cand.bbox
            tiled_candidates.append(
                BarcodeCandidate(
                    quad=cand.quad + offset,
                    bbox=(bx0 + tx, by0 + ty, bx1 + tx, by1 + ty),
                    score=cand.score,
                )
            )
    tiled_candidates.sort(key=lambda c: c.score, reverse=True)
    return tiled_candidates


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    return inter / float(area_a + area_b - inter)


def find_label_quad(crop_bgr: np.ndarray, bar_bbox: tuple[int, int, int, int], pad_frac: float = 0.6) -> np.ndarray | None:
    """Find the barcode *sticker's* own rectangular boundary (not just its
    bar pattern) in a padded region around the located bars.

    This exists only to feed the surface-normal estimate: a label's outer
    edge is a true straight-sided rectangle in the real world, whose
    photographed corners carry the actual keystone/perspective distortion
    we need. The bar-pattern blob used for decoding is often irregular
    enough that fitting it directly collapses to ``cv2.minAreaRect`` (a
    perfect, axis-fit parallelogram with no perspective information at
    all), which would silently make every normal come out fronto-parallel.
    Most barcode stickers are printed on plain white/light paper, so a
    brightness threshold cleanly separates the label from the (usually
    darker or differently colored) object surface it's stuck to.
    """
    x0, y0, x1, y1 = bar_bbox
    bw, bh = x1 - x0, y1 - y0
    px, py = int(bw * pad_frac), int(bh * pad_frac)
    h, w = crop_bgr.shape[:2]
    rx0, ry0 = max(0, x0 - px), max(0, y0 - py)
    rx1, ry1 = min(w, x1 + px), min(h, y1 + py)
    region = crop_bgr[ry0:ry1, rx0:rx1]
    if region.size == 0:
        return None

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    region_area = region.shape[0] * region.shape[1]
    contours = [c for c in contours if 0.05 * region_area < cv2.contourArea(c) < 0.95 * region_area]
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)

    hull = cv2.convexHull(largest)
    peri = cv2.arcLength(hull, True)
    quad = None
    for frac in (0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, frac * peri, True)
        if len(approx) == 4:
            candidate = _order_quad(approx)
            if not _quad_degenerate(candidate):
                quad = candidate
                break
    if quad is None:
        return None

    quad_area = cv2.contourArea(quad.astype(np.float32))
    bar_area = max(1, bw * bh)
    if quad_area > 6.0 * bar_area:
        # The brightness threshold needs contrast between the sticker's
        # white paper and the surface it's on; against an also-light
        # surface (e.g. a white bottle) it instead grabs the whole bright
        # object. A label can't plausibly be many times larger than its
        # own bar pattern, so treat that as "couldn't isolate the label".
        return None
    return quad + np.array([rx0, ry0], dtype=np.float32)


def rectify(crop_bgr: np.ndarray, quad: np.ndarray, out_height: int = 160, upsample: float = 3.0) -> np.ndarray:
    """Perspective-warp a barcode quadrilateral to a flat, upright strip
    suitable for scanline decoding. The quad's longer pair of opposite
    edges always becomes the output's width, regardless of how the
    corners happened to be labeled -- a barcode scanned "sideways" would
    otherwise collapse across its bars instead of along them."""
    tl, tr, br, bl = quad
    width_est = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height_est = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    if height_est > width_est:
        tl, tr, br, bl = tr, br, bl, tl  # rotate corner labels by 90 deg

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    # Upsample well beyond the quad's native pixel size: with only a few
    # pixels per barcode module, +/-1px of edge noise shifts the rounded
    # module count, which misaligns the whole symbol grouping downstream.
    out_width = int(max(width_top, width_bottom) * upsample)
    out_width = max(out_width, 64)
    quad = np.array([tl, tr, br, bl], dtype=np.float32)

    dst = np.array(
        [[0, 0], [out_width - 1, 0], [out_width - 1, out_height - 1], [0, out_height - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(crop_bgr, M, (out_width, out_height))
