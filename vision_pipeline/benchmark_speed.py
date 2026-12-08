"""Standalone 10x speed/consistency benchmark for Task 1/2/3.

Run manually (``python -m vision_pipeline.benchmark_speed``) -- deliberately
not wired into ``main.ipynb``: repeating heavy model inference 10x per cell
would make the thin demo notebook itself slow, defeating its purpose as a
quick entry point. This script is the reproducible source for the mean/
stdev and consistency numbers reported in the README's Results grid.

Model loading is warmed up once before any timed run (one real session only
ever pays that cost once too -- see the README's Performance section for
the separately-measured one-time load cost), so each timed run reflects
steady-state per-call cost, not a mix of "first call ever" and "later call."
"""

from __future__ import annotations

import statistics
import time

from . import config, imaging, pipeline, relationships

N_RUNS = 10


def _timed_runs(call, n: int = N_RUNS):
    """Returns (list of per-run wall times, list of per-run outputs)."""
    times, outputs = [], []
    for _ in range(n):
        t0 = time.time()
        outputs.append(call())
        times.append(time.time() - t0)
    return times, outputs


def _report(name: str, times: list[float], outputs: list) -> None:
    mean = statistics.mean(times)
    stdev = statistics.stdev(times) if len(times) > 1 else 0.0
    identical = all(o == outputs[0] for o in outputs)
    per_run = ", ".join(f"{t:.1f}s" for t in times)
    print(f"{name}: mean={mean:.1f}s stdev={stdev:.1f}s over {len(times)} runs")
    print(f"  per-run: {per_run}")
    print(f"  {len(times)}/{len(times)} outputs identical: {identical}")
    if not identical:
        for i, o in enumerate(outputs):
            print(f"  run {i}: {o!r}")
    print()


def run() -> None:
    image_1 = str(config.IMAGES_DIR / "input_7.jpg")
    image_2 = str(config.IMAGES_DIR / "input_1.jpg")

    def task1_call():
        scaled = imaging.load_scaled(image_1, long_edge=config.SEGMENTATION_LONG_EDGE)
        detections = pipeline.detect_objects(scaled, "all")
        return tuple((d.label, round(d.score, 3)) for d in detections)

    def task2_call():
        scaled = imaging.load_scaled(image_2, long_edge=config.SEGMENTATION_LONG_EDGE)
        detections = pipeline.detect_objects(scaled, "all")
        results = [pipeline.decode_barcode_for_detection(scaled, d) for d in detections]
        return tuple(
            (d.label, r.value if r else None, r.checksum_ok if r else None)
            for d, r in zip(detections, results)
        )

    def task3_full_call():
        scaled = imaging.load_scaled(image_1, long_edge=config.SEGMENTATION_LONG_EDGE)
        detections = pipeline.detect_objects(scaled, "all")
        catalog = relationships.Catalog()
        for d in detections:
            r = pipeline.decode_barcode_for_detection(scaled, d)
            if r is not None:
                catalog.add(d.label, r.value)
        return tuple(catalog.lookup("cardboard box"))

    # Warm up model loading once (not timed), same as a real session would.
    task1_call()

    print(f"=== Task 1: detect_objects({image_1!r}, 'all'), {N_RUNS} runs ===")
    _report("Task 1", *_timed_runs(task1_call))

    print(f"=== Task 2: detect + decode({image_2!r}, 'all'), {N_RUNS} runs ===")
    _report("Task 2", *_timed_runs(task2_call))

    print(f"=== Task 3, full cold call (detect+decode+catalog+lookup), "
          f"{image_1!r}, query='cardboard box', {N_RUNS} runs ===")
    _report("Task 3 (full)", *_timed_runs(task3_full_call))

    # Task 3's *own* incremental cost, isolated from Task 1/2's detection +
    # decode -- the catalog build + lookup alone, given already-computed
    # detections/decodes (what Task 3 actually adds on top of Task 1+2).
    scaled = imaging.load_scaled(image_1, long_edge=config.SEGMENTATION_LONG_EDGE)
    detections = pipeline.detect_objects(scaled, "all")
    precomputed = [(d, pipeline.decode_barcode_for_detection(scaled, d)) for d in detections]

    def task3_own_call():
        catalog = relationships.Catalog()
        for d, r in precomputed:
            if r is not None:
                catalog.add(d.label, r.value)
        return tuple(catalog.lookup("cardboard box"))

    print(f"=== Task 3, own cost only (catalog + lookup, detections/decodes "
          f"already computed), {N_RUNS} runs ===")
    _report("Task 3 (own cost)", *_timed_runs(task3_own_call))


if __name__ == "__main__":
    run()
