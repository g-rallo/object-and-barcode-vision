"""SAM box-prompted mask refinement.

Earlier design (superseded -- see README's decisions table): SAM proposed
category-agnostic regions on its own via a grid of point prompts, and CLIP
named each region after the fact. That is no longer how object
*localization* happens (see ``grounding.py``); SAM's remaining job is
narrower and more reliable -- given a box Grounding DINO already confirmed
contains a real object, segment within it to tighten that box to the
object's actual silhouette.
"""

from __future__ import annotations

import os
import time
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from segment_anything import SamPredictor, sam_model_registry

from . import config


def ensure_checkpoint() -> str:
    """Download the SAM vit_b checkpoint to the local cache if missing."""
    config.SAM_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SAM_CHECKPOINT_PATH
    if path.exists():
        return str(path)
    import urllib.request

    tmp = str(path) + ".part"
    urllib.request.urlretrieve(config.SAM_CHECKPOINT_URL, tmp)
    os.replace(tmp, path)
    return str(path)


def shrink_sam_resolution(sam, new_size: int, patch_size: int = 16):
    """Interpolate SAM's absolute position embedding down to a smaller
    working resolution so its image encoder's global-attention blocks
    operate on a smaller token grid (see ``config.SEGMENTATION_LONG_EDGE``
    for why this is necessary on a memory-constrained machine).

    Everything else -- patch embedding, attention weights, relative
    position tables -- is resolution-agnostic already: the conv-based patch
    embed just produces fewer tokens for a smaller input, and
    ``segment_anything``'s relative position tables are linearly
    interpolated at forward time to whatever token grid is actually in use.
    Only the absolute position embedding is a fixed-shape learned tensor
    that has to be resized explicitly, using the standard bicubic ViT
    position-embedding resize trick.
    """
    new_grid = new_size // patch_size
    pe = sam.image_encoder.pos_embed.data.permute(0, 3, 1, 2)  # (1, C, old, old)
    pe = F.interpolate(pe, size=(new_grid, new_grid), mode="bicubic", align_corners=False)
    pe = pe.permute(0, 2, 3, 1).contiguous()  # (1, new, new, C)
    sam.image_encoder.pos_embed = torch.nn.Parameter(pe)
    sam.image_encoder.img_size = new_size
    sam.prompt_encoder.image_embedding_size = (new_grid, new_grid)
    sam.prompt_encoder.input_image_size = (new_size, new_size)
    sam.prompt_encoder.mask_input_size = (4 * new_grid, 4 * new_grid)
    return sam


@lru_cache(maxsize=1)
def _load_predictor() -> SamPredictor:
    # Printed once per process (lru_cache means this body only ever runs
    # once) so a notebook run shows directly how much of its own wall time
    # was one-time model loading versus per-image inference.
    t0 = time.time()
    torch.set_num_threads(config.DEFAULT_NUM_THREADS)
    checkpoint = ensure_checkpoint()
    sam = sam_model_registry[config.SAM_MODEL_TYPE](checkpoint=checkpoint)
    if config.SEGMENTATION_LONG_EDGE != config.SAM_NATIVE_IMAGE_SIZE:
        sam = shrink_sam_resolution(sam, config.SEGMENTATION_LONG_EDGE)
    sam.to("cpu")
    sam.eval()
    predictor = SamPredictor(sam)
    print(f"[segmentation] SAM loaded in {time.time() - t0:.1f}s "
          f"(one-time; cached in-process for every later call)")
    return predictor


def unload_predictor() -> None:
    """Drop the cached SAM model so its memory can be reclaimed before a
    different model is loaded."""
    _load_predictor.cache_clear()


def refine_boxes(
    image_rgb: np.ndarray, boxes: list[tuple[int, int, int, int]]
) -> list[tuple[int, int, int, int]]:
    """Segment within each box and return each mask's own tight bounding
    box, reusing one cached image embedding for all of them (the expensive
    part is the encoder forward pass over the image, not the lightweight
    per-box mask decode -- this is the same "set_image once, predict many
    times" pattern the original point-grid design relied on).

    Falls back to a box's own original coordinates unchanged if SAM's mask
    for it is degenerate (shouldn't happen for a box Grounding DINO already
    confirmed, but a detector's box can occasionally land somewhere SAM
    can't resolve to a clean foreground blob, e.g. right at an image edge).
    """
    if not boxes:
        return []
    predictor = _load_predictor()
    predictor.set_image(image_rgb)
    refined = []
    for box in boxes:
        box_arr = np.array(box, dtype=np.float32)
        masks, scores, _ = predictor.predict(box=box_arr, multimask_output=False)
        mask = masks[0]
        ys, xs = np.where(mask)
        if ys.size == 0:
            refined.append(box)
        else:
            refined.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        del masks, mask
    predictor.reset_image()
    return refined
