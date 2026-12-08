"""Standalone systematic screenshot batch: every one of the 9 images, both
an ``"all"`` query and a specific named query, for Task 1 and Task 2, plus
a representative set of Task 3 lookups.

Deliberately not wired into ``main.ipynb`` -- the same reasoning as
``benchmark_speed.py``: ~18 real detection calls (20-180s each measured)
would make the thin demo notebook itself take the better part of an hour.
Run manually: ``python -m vision_pipeline.generate_screenshots``.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")  # headless: this writes files, never needs an interactive window

from . import notebook_support as ns

#: 1-3 real objects actually present in each photo (manually verified this
#: session by viewing every photo directly), used as each image's named
#: query alongside its own "all" query.
NAMED_QUERIES = {
    "input_1.jpg": ["bottle", "box"],
    "input_2.jpg": ["box", "sandal"],
    "input_3.jpg": ["bottle", "sandal"],
    "input_4.jpg": ["box", "bottle"],
    "input_5.jpg": ["mug", "scissors"],
    "input_6.jpg": ["mug", "sandal"],
    "input_7.jpg": ["cardboard box", "mug"],
    "input_8.jpg": ["mug", "scissors"],
    "input_9.jpg": ["banana", "keys"],
}

#: A representative set of Task 3 lookups across a few different images,
#: both directions (object name -> value, value -> name) -- not an
#: exhaustive grid, since Task 3's input shape (one lookup string) doesn't
#: fit the same all/named-query mold as Task 1/2.
TASK3_LOOKUPS = [
    ("input_7.jpg", "cardboard box"),
    ("input_7.jpg", "3386"),
    ("input_8.jpg", "cardboard box"),
    ("input_9.jpg", "banana"),
]


def run() -> None:
    t_start = time.time()
    images = list(NAMED_QUERIES)
    total = len(images) * 2
    done = 0

    for image_name in images:
        for query in ("all", NAMED_QUERIES[image_name]):
            done += 1
            print(f"\n=== [{done}/{total}] Task 1+2, {image_name}, query={query!r} ===", flush=True)
            t0 = time.time()
            ns.run_task1(image_name, query)
            ns.run_task2(image_name, query)
            print(f"[{done}/{total}] done in {time.time() - t0:.1f}s "
                  f"(elapsed total: {time.time() - t_start:.1f}s)", flush=True)

    print(f"\n=== Task 3: {len(TASK3_LOOKUPS)} representative lookups ===", flush=True)
    for image_name, query in TASK3_LOOKUPS:
        print(f"\n--- {image_name}, lookup({query!r}) ---", flush=True)
        ns.run_task3(image_name, query, screenshot=True)

    print(f"\nAll done in {time.time() - t_start:.1f}s total.", flush=True)


if __name__ == "__main__":
    run()
