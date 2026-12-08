"""Text-conditioned, zero-shot object localization via Grounding DINO.

Architecture swap (replacing a SAM point-grid + per-crop CLIP classifier):
a prior design proposed category-agnostic regions geometrically (a grid of
point prompts) and asked CLIP to name each one *after the fact*, with no
reject option built into the detector itself -- precision was entirely
CLIP's job. That structurally allowed two failure modes no amount of
threshold-tuning fixed: a background region CLIP merely finds the
*closest-sounding* label for (nothing stops it from winning), and one
physical object the point grid happens to split into two masks (a tool's
metal head vs. its rubber handle) with no box-level signal that they
belong together.

Grounding DINO is also a zero-shot, open-vocabulary model -- not a
closed-set detector like YOLO/Faster R-CNN/SSD, which is what the task
constraints rule out -- but it matches each text query against the whole
image *before* proposing any box, with its own learned confidence gate per
query, and returns one box per matched phrase rather than per
geometrically-sampled point. That fixes both failure modes by construction:
a phrase with no real match in the image simply doesn't clear the
detector's confidence threshold, and a physical object is one detection
target for one phrase, not whatever a point grid happened to fragment it
into.

SAM still has a role (per the architecture decision): once Grounding DINO
confirms a box, SAM segments *within* that box to tighten it to the
object's actual silhouette, rather than Grounding DINO's sometimes-loose
box.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from . import config


@dataclass
class GroundedBox:
    label: str
    score: float
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1, full-image pixel coords


def unload_grounding_dino() -> None:
    _load_model.cache_clear()


@lru_cache(maxsize=1)
def _load_model():
    # Printed once per process (this function only ever runs once thanks to
    # lru_cache) so a notebook run shows directly how much of its own wall
    # time was one-time model loading versus per-image inference, rather
    # than leaving that split to be inferred or assumed.
    t0 = time.time()
    torch.set_num_threads(config.DEFAULT_NUM_THREADS)
    processor = AutoProcessor.from_pretrained(config.GROUNDING_DINO_MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(config.GROUNDING_DINO_MODEL_ID)
    model.eval()
    print(f"[grounding] Grounding DINO loaded in {time.time() - t0:.1f}s "
          f"(one-time; cached in-process for every later call)")
    return model, processor


def detect(
    image_rgb: np.ndarray,
    queries: list[str],
    box_threshold: float = 0.33,
    text_threshold: float = 0.25,
) -> list[GroundedBox]:
    """Locate every query phrase Grounding DINO finds in the image.

    ``queries`` is used verbatim as candidate phrases (Grounding DINO's own
    convention: lowercase, period-separated) -- the caller decides whether
    that's the user's exact requested names or a generic open-vocabulary
    noun list for "all".
    """
    from PIL import Image

    model, processor = _load_model()
    text = ". ".join(q.strip().lower() for q in queries) + "."
    pil_img = Image.fromarray(image_rgb)

    inputs = processor(images=pil_img, text=text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids,
        threshold=box_threshold, text_threshold=text_threshold,
        target_sizes=[pil_img.size[::-1]],
    )[0]

    boxes = []
    for raw_label, score, box in zip(results["text_labels"], results["scores"], results["boxes"]):
        x0, y0, x1, y1 = [int(round(v)) for v in box.tolist()]
        label = _clean_label(raw_label, queries)
        boxes.append(GroundedBox(label=label, score=float(score), bbox=(x0, y0, x1, y1)))
    return boxes


def _clean_label(raw_label: str, queries: list[str]) -> str:
    """Grounding DINO's phrase grounding matches *token spans* against the
    whole period-separated query string, not one query phrase at a time --
    when two adjacent vocabulary phrases both attend near the same box
    (e.g. "bottle. water bottle." both describing one object), the raw
    predicted phrase can bleed across the period into a run-on string like
    "bottle water bottle", or skip over a phrase it didn't attend to and
    splice its neighbors together (e.g. "shoe. boot. sandal." -> "shoe
    sandal", silently dropping "boot"). Snapping back to whichever of the
    *caller's own* query phrases is the longest case-insensitive substring
    match of the raw text recovers one clean label without hardcoding any
    category -- the match set is exactly the open vocabulary the caller
    passed in, so an unseen query string degrades to being kept as-is
    rather than silently mangled.
    """
    raw_lower = raw_label.lower().strip()
    matches = [q for q in queries if q.strip().lower() in raw_lower]
    if not matches:
        return raw_label
    return max(matches, key=len)
