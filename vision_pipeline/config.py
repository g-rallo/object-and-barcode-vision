"""Shared paths and constants for the vision pipeline.

All downloaded model weights are cached outside the repository (default
``~/.cache/vision_pipeline``, overridable via ``VISION_PIPELINE_CACHE``) so
nothing heavy is ever committed.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = REPO_ROOT / "Input_images"
OUTPUTS_DIR = REPO_ROOT / "Output_images"
#: Titled matplotlib figures (image + "image.jpg -- TaskN, query=..." title
#: baked in, exactly as shown inline in the notebook) live directly under
#: ``OUTPUTS_DIR``, one subfolder per task (``task_1/``, ``task_2/``,
#: ``task_3/``) -- the systematic batch's own naming already makes every
#: filename unique, so no extra nesting level is needed.
SCREENSHOTS_DIR = OUTPUTS_DIR

CACHE_DIR = Path(os.environ.get("VISION_PIPELINE_CACHE", str(Path.home() / ".cache" / "vision_pipeline")))
# HF_HOME must be set before `transformers` is first imported anywhere in the
# process to take effect; centralizing the default here (rather than in each
# notebook that happens to import this package first) means any entry point
# gets the same outside-the-repo cache location for free.
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "hf"))
SAM_CHECKPOINT_DIR = CACHE_DIR / "sam"
SAM_CHECKPOINT_PATH = SAM_CHECKPOINT_DIR / "sam_vit_b_01ec64.pth"
SAM_CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
SAM_MODEL_TYPE = "vit_b"

GROUNDING_DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"

# Working resolution Grounding DINO sees the photo downscaled to. Measured
# head-to-head against 640px: at 640, several objects in these photos
# (notably the wrench) simply weren't detected at all regardless of which
# vocabulary phrase was tried; 1024 recovered them reliably. This is
# independent of SAM's own working resolution below -- the two models are
# no longer run on the same shared downscale (see ``pipeline.detect_objects``).
GROUNDING_DINO_LONG_EDGE = 1024

# Internal working resolution for SAM's box-refinement stage. SAM vit_b's
# own image encoder pads/resizes every input up to its *trained* square
# size (1024x1024 for the stock checkpoint) regardless of how small the
# input already is, and its four global-attention blocks materialize an
# (N, N) attention matrix over that resolution's full 64x64 token grid --
# that one-time encoder forward pass alone was measured to spike CPU RSS by
# ~2GB on this machine. This cost comes from the encoder's *configured*
# size, not from how large the actual input handed to it is (it gets
# resized/padded up to that size regardless), so it applies the same way
# whether SAM segments the whole photo or one small per-object crop.
# `segmentation.shrink_sam_resolution` interpolates the encoder's position
# embedding down to match a smaller working size so the token grid (and the
# O(N^2) attention cost) shrinks with it; rel-pos tables already
# auto-interpolate at forward time, so no other weights need touching. 640
# was chosen after measuring 512/640/768/1024 head-to-head: it keeps the
# encoder spike to a well-tolerated ~1.3GB vs 1024's ~3GB, while 640's
# mask-confidence score was in fact the best of the four sizes tested.
SEGMENTATION_LONG_EDGE = 640
SAM_NATIVE_IMAGE_SIZE = 1024

DEFAULT_NUM_THREADS = min(4, os.cpu_count() or 1)

# Generic open-vocabulary candidate nouns passed to Grounding DINO as the
# text query when the user asks for "all" objects rather than naming
# specific ones. Not a closed detection head -- just a list of candidate
# phrases a zero-shot, text-conditioned detector matches against the image
# at inference time, so any of these (or none) can match an unseen scene.
GENERIC_VOCABULARY = [
    "bottle", "water bottle", "cardboard box", "box", "wrench", "tool",
    "shoe", "boot", "sandal", "slipper", "flip flop", "mitt", "glove",
    "bag", "backpack", "mug", "cup", "can", "book", "notebook", "phone",
    "charger", "cable", "tape", "roll of tape", "jar", "container", "toy",
    "ball", "hat", "helmet", "pliers", "hammer", "screwdriver", "scissors",
    "flashlight", "remote control", "keyboard", "mouse", "headphones",
    "watch", "wallet", "sunglasses",
]
