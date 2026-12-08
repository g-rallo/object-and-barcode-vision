"""Top-level orchestration tying the individual stages into the three
tasks the assignment asks for. This module has no model logic of its own
-- it just sequences calls into ``grounding``/``segmentation`` (task 1),
``barcode_locate``/``code128``/``normals`` (task 2), and ``relationships``
(task 3), and draws the combined overlay.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import barcode_locate, code128, config, grounding, imaging, normals, segmentation


@dataclass
class Detection:
    label: str
    bbox: tuple[int, int, int, int]  # full-resolution image coordinates
    score: float


@dataclass
class BarcodeResult:
    detection: Detection
    bbox: tuple[int, int, int, int]       # full-resolution
    quad: np.ndarray                       # full-resolution, bar-pattern fit
    label_quad: np.ndarray | None          # full-resolution, sticker-edge fit (for the normal)
    value: str
    checksum_ok: bool
    arrow_2d: tuple[tuple[float, float], tuple[float, float]] | None


def _nms(boxes: list[grounding.GroundedBox], iou_thresh: float = 0.5, contain_thresh: float = 0.7) -> list[grounding.GroundedBox]:
    """Keep the highest-scoring box in each cluster of heavily-overlapping
    detections, regardless of label. Grounding DINO decodes each text
    query somewhat independently, so a single real object (or one patch of
    background clutter) can occasionally clear the confidence threshold
    for more than one vocabulary phrase at the same location -- including
    two phrases each latching onto a *different sub-region* of the same
    object (a mitt's "glove" box covering just its top half, say, next to
    a "sandal" box covering the whole thing), which plain IoU alone can
    miss since the smaller box's area dilutes the overlap fraction. A
    containment check (what fraction of the *smaller* box sits inside the
    larger one) catches that case too.
    """
    boxes = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: list[grounding.GroundedBox] = []
    for b in boxes:
        bx0, by0, bx1, by1 = b.bbox
        b_area = max(1, (bx1 - bx0) * (by1 - by0))
        redundant = False
        for k in kept:
            kx0, ky0, kx1, ky1 = k.bbox
            ix0, iy0 = max(bx0, kx0), max(by0, ky0)
            ix1, iy1 = min(bx1, kx1), min(by1, ky1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = (ix1 - ix0) * (iy1 - iy0)
            k_area = max(1, (kx1 - kx0) * (ky1 - ky0))
            iou = inter / float(b_area + k_area - inter)
            contained = inter / float(min(b_area, k_area))
            if iou > iou_thresh or contained > contain_thresh:
                redundant = True
                break
        if not redundant:
            kept.append(b)
    return kept


def detect_objects(scaled: imaging.ScaledImage, queries: list[str] | str) -> list[Detection]:
    """Task 1. ``queries`` is either a list of requested object-name
    strings or the literal string "all". Grounding DINO locates and names
    objects directly from the text query in one pass (see ``grounding.py``
    for why this replaced a propose-then-classify design); SAM then
    tightens each confirmed box to the object's actual silhouette.

    Grounding DINO and SAM run at two different working resolutions here,
    deliberately: Grounding DINO sees a larger (1024px) downscale of the
    whole photo, because its detection quality measurably needs more than
    640px to resolve smaller/less-generic-shaped objects. SAM stays at its
    existing memory-safe shrunk resolution (``config.SEGMENTATION_LONG_EDGE``,
    the same 640px copy used elsewhere), refining every detected box
    against *one* cached image embedding -- re-running SAM's encoder once
    per object instead of once per image was tried first and cost ~8s per
    object for no accuracy benefit over reusing a single pass, since the
    encoder cost comes from its configured resolution regardless of input
    size either way.
    """
    all_mode = isinstance(queries, str) and queries.strip().lower() == "all"
    text_queries = config.GENERIC_VOCABULARY if all_mode else list(queries)

    detect_scale = imaging.load_scaled_from_bgr(scaled.original_bgr, long_edge=config.GROUNDING_DINO_LONG_EDGE)
    raw_boxes = grounding.detect(detect_scale.small_rgb, text_queries)
    raw_boxes = _nms(raw_boxes)
    if not raw_boxes:
        return []

    boxes_640 = [scaled.box_to_small(detect_scale.box_to_original(b.bbox)) for b in raw_boxes]
    refined_640 = segmentation.refine_boxes(scaled.small_rgb, boxes_640)

    detections = []
    for gb, refined in zip(raw_boxes, refined_640):
        box_full = scaled.box_to_original(refined)
        detections.append(Detection(label=gb.label, bbox=box_full, score=gb.score))
    return detections


def decode_barcode_for_detection(scaled: imaging.ScaledImage, detection: Detection) -> BarcodeResult | None:
    """Task 2, for one already-detected object."""
    # No padding here: the morphological closing in ``find_barcodes`` uses
    # a fixed-size kernel, so its results are sensitive to the crop's exact
    # dimensions (documented limitation -- see README). The SAM-detected
    # object box is already a tight fit, which is what the kernel size was
    # tuned against.
    #
    # ``scaled.original_bgr`` is the full, never-downscaled source image --
    # the 640px copy SAM runs on (``scaled.small_rgb``) is used only to find
    # *where* each object is; every pixel measurement from here on
    # (localization, rectification, decoding) reads from the original.
    crop, (ox, oy) = imaging.crop_box_with_offset(scaled.original_bgr, detection.bbox, pad_frac=0.0)
    candidates = barcode_locate.find_barcodes_robust(crop)
    if not candidates:
        return None

    # Localization confidence (the transition-count score used to rank
    # candidates) and decode success are different questions, and must stay
    # decoupled: trying only the top-ranked candidate and giving up the
    # moment *it* fails to decode silently drops real barcodes whenever a
    # lower-ranked candidate was actually the right one. Every candidate
    # gets a real decode attempt; checksum validity (not ranking) decides
    # which result to keep.
    best = None  # (candidate, decoded, label_quad_local, decode_quad_local)
    for c in candidates:
        # Rectify with the sticker's own straight-edged boundary quad when
        # it's available, not the bar pattern's own (often noisier) blob
        # fit: the bar blob's shape depends on which bars happened to merge
        # together under morphological closing, so using it directly for
        # the perspective warp bakes that noise into every bar-width
        # measurement, position-dependently, before decoding even starts.
        # The label's own edges are a true straight rectangle in the real
        # world, so warping from *that* to a fronto-parallel rectangle is
        # the geometrically correct correction.
        label_quad_local = barcode_locate.find_label_quad(crop, c.bbox)
        decode_quad_local = label_quad_local if label_quad_local is not None else c.quad
        strip = barcode_locate.rectify(crop, decode_quad_local, out_height=120, upsample=3.0)
        result = code128.decode_strip(strip)
        if result is None:
            continue
        if best is None or (result.checksum_ok and not best[1].checksum_ok):
            best = (c, result, label_quad_local, decode_quad_local)
        if result.checksum_ok:
            break
    if best is None:
        return None
    cand, decoded, label_quad_local, normal_quad_local = best

    offset = np.array([ox, oy], dtype=np.float32)
    quad_full = cand.quad + offset
    label_quad_full = label_quad_local + offset if label_quad_local is not None else None
    bbox_full = (cand.bbox[0] + ox, cand.bbox[1] + oy, cand.bbox[2] + ox, cand.bbox[3] + oy)

    normal_quad_full = normal_quad_local + offset
    normal = normals.estimate_normal(normal_quad_full, scaled.original_bgr.shape)
    arrow_2d = None
    if normal is not None:
        arrow_len = 3.0 * max(
            np.linalg.norm(normal_quad_full[1] - normal_quad_full[0]),
            np.linalg.norm(normal_quad_full[3] - normal_quad_full[0]),
        )
        min_len = 0.08 * max(scaled.original_bgr.shape[:2])
        arrow_2d = normals.project_arrow(normal, scaled.original_bgr.shape, length_px=max(arrow_len, min_len))

    return BarcodeResult(
        detection=detection,
        bbox=bbox_full,
        quad=quad_full,
        label_quad=label_quad_full,
        value=decoded.text,
        checksum_ok=decoded.checksum_ok,
        arrow_2d=arrow_2d,
    )


def draw_detections(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    vis = image_bgr.copy()
    for d in detections:
        imaging.draw_detection_box(vis, d.bbox, label=d.label)
    return vis


def _printable_label(value: str, checksum_ok: bool) -> str:
    safe = "".join(ch if ch.isprintable() else "·" for ch in value) or "·"
    return safe if checksum_ok else f"{safe} (unverified)"


def draw_barcodes(image_bgr: np.ndarray, results: list[BarcodeResult], draw_object_box: bool = True) -> np.ndarray:
    vis = image_bgr.copy()
    for r in results:
        if draw_object_box:
            imaging.draw_detection_box(vis, r.detection.bbox, label=r.detection.label)
        imaging.draw_barcode_overlay(vis, r.quad, _printable_label(r.value, r.checksum_ok))
        if r.arrow_2d is not None:
            imaging.draw_normal_arrow(vis, *r.arrow_2d)
    return vis


def unload_models() -> None:
    segmentation.unload_predictor()
    grounding.unload_grounding_dino()
