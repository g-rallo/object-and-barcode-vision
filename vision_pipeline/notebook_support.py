"""Thin orchestration + display helpers for ``main.ipynb``.

Nothing here changes any Task 1/2/3 logic -- every function below just
calls straight into ``pipeline.py`` / ``relationships.py`` and renders or
prints the result, so ``main.ipynb``'s own cells can stay a few lines each
instead of carrying plotting/orchestration boilerplate.
"""

from __future__ import annotations

import re
import time

import cv2
import matplotlib.pyplot as plt

from . import config, imaging, pipeline, relationships

#: Maps the plain filename a notebook reader types (e.g. "input_1.jpg") to
#: its full path, so a "select image" cell can be a single clearly-labeled
#: string variable rather than needing `os.path.join` boilerplate.
IMAGE_PATHS = {f"input_{i}.jpg": str(config.IMAGES_DIR / f"input_{i}.jpg") for i in range(1, 10)}

#: (image_name, repr(query)) -> (scaled, detections, barcode_results). More
#: than one example cell in this notebook queries the same image for the
#: same thing (Task 3 always queries "all" internally, and two Task 3 cells
#: on the same image both do), so without this cache each of those cells
#: would silently re-run the full Grounding DINO + SAM detection pass (and
#: the barcode decode) from scratch on work this same notebook run already
#: did -- found by measuring, not assumed. ``barcode_results[i]`` is
#: ``None`` when ``detections[i]`` has no decodable barcode.
_cache: dict[tuple[str, str], tuple] = {}


def _get_detections_and_barcodes(image_name: str, query: list[str] | str):
    """Not printed to the notebook's own output -- that's each ``run_taskN``
    function's job -- but still measured internally (see each function's
    own ``Execution time:`` line) so a cache hit genuinely costs ~0s, not
    just appears to."""
    key = (image_name, repr(query))
    if key in _cache:
        return _cache[key]

    scaled = imaging.load_scaled(IMAGE_PATHS[image_name], long_edge=config.SEGMENTATION_LONG_EDGE)
    detections = pipeline.detect_objects(scaled, query)
    barcode_results = [pipeline.decode_barcode_for_detection(scaled, d) for d in detections]

    value = (scaled, detections, barcode_results)
    _cache[key] = value
    return value


def show_image(
    image_bgr, title: str = "", figsize: tuple[float, float] = (10, 6.5),
    save_path=None,
) -> None:
    plt.figure(figsize=figsize)
    plt.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def _slug(text: str) -> str:
    """Filesystem-safe fragment for a screenshot filename -- a query word's
    own internal spaces are dropped (``"flip flop"`` -> ``"flipflop"``);
    anything else unsafe (a Task 3 barcode value can contain non-printable
    characters, see README's Task 2 section) becomes an underscore."""
    safe = re.sub(r"[^A-Za-z0-9]+", "_", text.replace(" ", "")).strip("_")
    return safe or "value"


def _image_num(image_name: str) -> str:
    return image_name.rsplit(".", 1)[0].rsplit("_", 1)[-1]


def _query_descriptor(query: list[str] | str) -> str:
    if isinstance(query, str):
        return "all" if query == "all" else _slug(query)
    return "_".join(_slug(q) for q in query)


def _screenshot_path(task_num: int, image_name: str, query: list[str] | str):
    """``Output_images/task_<N>/task_<N>_input_<M>_<descriptor>.jpg`` --
    distinct enough between the all-query and named-query cases on the
    same image that neither can ever silently overwrite the other
    (verified: `all` can never collide with a slugified real object
    name)."""
    name = f"task_{task_num}_input_{_image_num(image_name)}_{_query_descriptor(query)}.jpg"
    return config.SCREENSHOTS_DIR / f"task_{task_num}" / name


def _safe_text(value: str) -> str:
    """Printable approximation of a decoded string for console display --
    a real decode can contain non-printable control characters (see
    README's Task 2 section), which this swaps for a visible placeholder
    rather than printing raw escape sequences."""
    return "".join(ch if ch.isprintable() else "·" for ch in value) or "·"


def run_task1(image_name: str, query: list[str] | str):
    """Task 1: detect/identify the requested objects (``query`` is ``"all"``
    or a list of name strings), display the bounding-box overlay, and save
    it under ``Output_images/task_1/``."""
    t0 = time.time()
    scaled, detections, _ = _get_detections_and_barcodes(image_name, query)
    vis = pipeline.draw_detections(scaled.original_bgr, detections)
    out_dir = config.OUTPUTS_DIR / "task_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "all" if isinstance(query, str) else "_".join(q.replace(" ", "-") for q in query)
    out_path = out_dir / f"{image_name.rsplit('.', 1)[0]}_task1_{tag}.jpg"
    cv2.imwrite(str(out_path), vis)
    screenshot_path = _screenshot_path(1, image_name, query)

    show_image(vis, title=f"{image_name} -- Task 1, query={query!r}", save_path=screenshot_path)
    if detections:
        print("Objects found:")
        for d in detections:
            print(f"- {d.label.title()} (confidence {round(d.score, 3)})")
    else:
        print("No objects found for this query.")
    print(f"Execution time: {time.time() - t0:.1f}s")
    return scaled, detections


def run_task2(image_name: str, query: list[str] | str):
    """Task 2: detect + decode the barcode for each requested object
    (``query`` is ``"all"`` or a list of name strings), display bounding
    box + decoded value + 3D surface-normal arrow for every match, and
    save the overlay under ``Output_images/task_2/``."""
    t0 = time.time()
    scaled, detections, barcode_results = _get_detections_and_barcodes(image_name, query)
    results = [r for r in barcode_results if r is not None]
    vis = pipeline.draw_barcodes(scaled.original_bgr, results)
    out_dir = config.OUTPUTS_DIR / "task_2"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "all" if isinstance(query, str) else "_".join(q.replace(" ", "-") for q in query)
    out_path = out_dir / f"{image_name.rsplit('.', 1)[0]}_task2_{tag}.jpg"
    cv2.imwrite(str(out_path), vis)
    screenshot_path = _screenshot_path(2, image_name, query)

    show_image(vis, title=f"{image_name} -- Task 2, query={query!r}", save_path=screenshot_path)
    if detections:
        print("Barcodes decoded:")
        for d, r in zip(detections, barcode_results):
            if r is None:
                print(f"- {d.label.title()}: no barcode found")
            else:
                verified = "checksum verified" if r.checksum_ok else "checksum not verified"
                print(f"- {d.label.title()}: value='{_safe_text(r.value)}' ({verified})")
    else:
        print("No objects found for this query.")
    print(f"Execution time: {time.time() - t0:.1f}s")
    return scaled, detections, results


def run_task3(image_name: str, query: str, screenshot: bool = False) -> list[str]:
    """Task 3: build the object<->barcode catalog from this image's own
    Task 1+2 output (every object, not just ``query``), then look up
    ``query`` in whichever direction it matches -- an object-name string
    returns its barcode value(s); a barcode-value string returns the
    object name. ``screenshot=True`` additionally saves a titled figure:
    Task 3 has no image of its own, so it reuses the same image's full
    Task 2 overlay (box + decoded value + normal arrow for every object),
    titled with this specific lookup."""
    t0 = time.time()
    scaled, detections, barcode_results = _get_detections_and_barcodes(image_name, "all")
    catalog = relationships.Catalog()
    for d, r in zip(detections, barcode_results):
        if r is not None:
            catalog.add(d.label, r.value)

    print(f"Catalog built from {image_name}:")
    for label, values in catalog.label_to_values.items():
        values_str = ", ".join(_safe_text(v) for v in values)
        print(f"- {label.title()}: {values_str}")

    answer = catalog.lookup(query)
    is_object_name = query in catalog.label_to_values or any(
        label.lower() == query.lower() for label in catalog.label_to_values
    )
    print()
    if not answer:
        result_line = f"'{query}' does not match any known object or barcode value in this image."
    elif is_object_name:
        result_line = f"- {query.title()} -> barcode value: {', '.join(_safe_text(v) for v in answer)}"
    else:
        result_line = f"- {_safe_text(query)} -> object name: {answer[0]}"
    print(result_line)

    if screenshot:
        results = [r for r in barcode_results if r is not None]
        vis = pipeline.draw_barcodes(scaled.original_bgr, results)
        title = f"{image_name} -- Task 3, lookup({query!r}): {result_line.lstrip('- ')}"
        name = f"task_3_input_{_image_num(image_name)}_lookup_{_slug(query)}.jpg"
        show_image(vis, title=title, save_path=config.SCREENSHOTS_DIR / "task_3" / name)

    print(f"Execution time: {time.time() - t0:.1f}s")
    return answer
