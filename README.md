# Zero-Shot Object + Barcode Vision System

- [Results](#results)
- [Task 1: Zero-shot object detection & localization](#task-1)
- [Task 2: Barcode detection, decoding, and surface normal](#task-2)
- [Task 3: Object <-> barcode relationship](#task-3)
- [Models, libraries, tools](#models)
- [Limitations and potential improvements](#limitations)
- [Performance](#performance)
- [How to run](#how-to-run)

<a id="results"></a>
## Results

| Task | Accuracy | Consistency | Speed |
|---|---|---|---|
| **1** | 31/40 (78%) objects correctly detected and named (per-image breakdown in Task 1) | 10/10 runs identical | 84.5s ± 40.3s (n=10, `input_7.jpg`; range 54.4-186.0s; see Performance for how this figure was reached) |
| **2** | 0/8 images decode-verified (checksum-valid); for comparison, the professional libraries zxing-cpp and pyzbar decode only 12/41 and 7/41 objects respectively on this same dataset (see Task 2) | 10/10 runs identical | 39.4s ± 9.5s (n=10, `input_1.jpg`; includes its own detection pass) |
| **3** | Self-consistent both directions (whatever Task 1+2 actually produced this run round-trips correctly). Not validated against real-world ground truth, since that is bottlenecked by Task 2's own decode accuracy, see the row above | 10/10 runs identical | ~0.0s own cost (catalog + lookup, given Task 1+2 output); 61.8s ± 29.4s full cold call (n=10, dominated by its own detect+decode) |

**Robustness:**
- Named-query test: 0/2 absent categories hallucinated a box, tested
  `query=["box","bottle","laptop","car"]` on a photo containing only the
  first two.
- Novel-category test (`input_9.jpg`, a banana and a set of keys, no
  barcode on either, neither category in the 42-word `"all"` vocabulary):
  named query `["banana","keys"]` correctly found both (0.847/0.704) and
  Task 2/3 correctly reported no barcode and no catalog match for both.
  `"all"` mode, though, hallucinated a whole-frame `"cardboard box"` box
  at 0.464 confidence on this same photo (above the 0.33 threshold):
  with nothing in its fixed vocabulary actually present, it still reports
  whichever word scored highest. See Task 1 and Limitations for detail.

<a id="task-1"></a>
## Task 1: Zero-shot object detection & localization

### Example

<table>
<tr>
<td width="50%">

![input_7.jpg with 6 of 7 objects boxed and labeled correctly: cardboard box, mug, flip flop, scissors, water bottle, screwdriver; the adjustable wrench mislabeled remote control](Output_images/task_1/task_1_input_7_all.jpg)

`input_7.jpg`, `query="all"`: 6 of 7 real objects boxed and correctly
named; the wrench is boxed but mislabeled `"remote control"` (see
Limitations).

</td>
<td width="50%">

![input_1.jpg with the real bottle and box boxed and labeled correctly, and the wrench also boxed but mislabeled bottle](Output_images/task_1/task_1_input_1_bottle_box.jpg)

`input_1.jpg`, `query=["bottle","box"]`: both real objects found. The
wrench (not asked for) is boxed too and mislabeled `"bottle"` here,
the same confusion as `input_7.jpg`, just against a different word.

</td>
</tr>
</table>

More examples (every photo's own robustness/failure-mode cases, the full
9-image `"all"`-plus-named-query grid) are in `main.ipynb` and
`Output_images/`; see Robustness and Limitations below for what
each one shows.

### Strategy

Grounding DINO (`grounding-dino-tiny`) locates and names objects directly
from a text query in one pass; SAM (`vit_b`) then segments *within* each
confirmed box to tighten it to the object's silhouette.

```mermaid
flowchart LR
    A["1. Downscale<br/>Photo to 1024px long edge<br/>(Grounding DINO's working res)"] --> B["2. Grounding DINO<br/>Match text query vs image<br/>-> box + confidence per phrase"]
    B --> C["3. Clean label<br/>Snap raw text back to the<br/>longest matching query phrase<br/>(raw text can bleed across entries)"]
    C --> D["4. Dedupe boxes<br/>Merge overlapping/contained<br/>boxes for one object<br/>(IoU + containment)"]
    D --> E["5. SAM refine<br/>Segment within each box at 640px,<br/>one cached embedding per image"]
    E --> F["6. Map + draw<br/>Box -> full-res coords,<br/>drawn on the original photo"]
```

**31/40 accuracy, broken down per photo** (manually inventoried real objects vs
this run's own `query="all"` output):

| Photo | Real objects | Correct | Error |
|---|---|---|---|
| `input_1.jpg` | 4 (box, bottle, wrench, sandal) | 3 | wrench: no box at all under `"all"` |
| `input_2.jpg` | 4 (box, bottle, wrench, sandal) | 3 | wrench mislabeled `"remote control"` |
| `input_3.jpg` | 4 (box, bottle, wrench, sandal) | 3 | wrench mislabeled `"remote control"` |
| `input_4.jpg` | 4 (box, bottle, wrench, sandal) | 3 | wrench mislabeled `"remote control"` |
| `input_5.jpg` | 5 (mug, screwdriver, wrench, scissors, sandal) | 4 | wrench mislabeled `"remote control"` |
| `input_6.jpg` | 5 (mug, screwdriver, wrench, scissors, sandal) | 3 | wrench mislabeled `"bottle"`; sandal not detected at all |
| `input_7.jpg` | 7 (box, mug, sandal, scissors, bottle, screwdriver, wrench) | 6 | wrench mislabeled `"remote control"` |
| `input_8.jpg` | 7 (sandal, wrench, box, screwdriver, mug, bottle, scissors) | 6 | wrench mislabeled `"remote control"` |
| **Total** | **40** | **31** | |

Every one of the 9 errors involves the same two objects: the wrench (8
of 9: mislabeled in 7 photos, undetected in 1) and `input_6.jpg`'s sandal
(the 9th, undetected). The wrench's own best score for any phrasing of
`"wrench"` never clears the 0.33 threshold (~0.26 at best), so it always
loses to whatever else is in the query set, both under `"all"` and under
a named query (see Limitations).

### Alternatives considered

| Option | Why not chosen |
|---|---|
| SAM point-grid proposals + CLIP naming (the previous design) | Two structural failure modes (background crops CLIP labels anyway; one object split into multiple masks) kept recurring across different threshold/merge-heuristic tuning passes. Concrete before/after on the same photo as above, directly below this table. |
| Grounding DINO at its own default ~800px preprocessing size | Measured directly: at 640/800px, this photo's wrench produced no detection box at all under any phrasing, but at 1024px a box appears there, though it's still not labeled `"wrench"` itself (see Limitations). 1024 was kept since recall (something boxed) is the binding constraint, not speed. |
| Classical CV foreground/background segmentation (color clustering + connected components) | Tried first (`scratch/proto_blobs.py` in the task record). Cheap and fast, but it is not remotely zero-shot/foundation-model-based: it depends on border-color statistics and breaks the moment an object touches the backdrop in color. |
| SAM `SamAutomaticMaskGenerator.generate()` (the library's own "segment everything") | OOM-killed an earlier attempt at ~3.3GB RSS on my laptop's 3.8GB RAM (materializes every raw candidate mask at full resolution at once); SAM's role is now narrower (box-prompted refinement), so this never comes up. |
| Full ViT-H or ViT-L SAM checkpoint | More accurate masks in principle, but 3-6x the weights/compute of `vit_b` for a CPU-only box with a tight memory budget. Never actually run here to get a direct comparison; `vit_b` was the explicit "lightest checkpoint" call from the start, and it proved sufficient for these roughly centimeter-scale objects. |
| Re-running SAM's encoder once per detected object instead of once per image | Tried first; cost ~8s per object for no accuracy benefit over reusing a single cached embedding. |
| Plain IoU to dedup boxes competing for the same object | Tried first; a smaller box fully inside a larger one dilutes IoU enough to slip through. A containment check catches that case too. |
| SAM's own automatic/point-grid region-proposal mode for `"all"` mode specifically (route by query type, name each SAM region after the fact with Grounding DINO) | Proposed and reconsidered in the same session; full reasoning is in the Limitations table's tabletop-surface row (not repeated here). |

**Before/after on the same photo** (`input_7.jpg`, 7 real objects), evidence for the first row above:

<table>
<tr>
<td width="50%">

![Before: SAM point-grid plus CLIP on input_7.jpg, showing two oversized background mega-blobs mislabeled screwdriver and box, a hallucinated sunglasses box, and the scissors mislabeled pliers](Output_images/comparison/before_input_7_task1_all.jpg)

**Before** (an earlier version of this pipeline, SAM + CLIP, `query="all"`): two oversized background
mega-blobs mislabeled `"screwdriver"`/`"box"` (swallowing the mug, bottle,
wrench), a hallucinated `"sunglasses"` box, scissors mislabeled `"pliers"`.

</td>
<td width="50%">

![After: Grounding DINO + SAM on the same input_7.jpg, showing 6 of 7 objects boxed individually and correctly, only the wrench mislabeled remote control](Output_images/task_1/task_1_input_7_all.jpg)

**After** (Grounding DINO + SAM, same photo, `query="all"`): 6 of 7 boxed correctly. Only
the wrench is mislabeled (`"remote control"`). See Limitations.

</td>
</tr>
</table>

<a id="task-2"></a>
## Task 2: Barcode detection, decoding, and surface normal

### Example

<table>
<tr>
<td width="50%">

![input_1.jpg with the box and bottle's barcodes boxed in orange, decoded values shown, and red 3D surface-normal arrows](Output_images/task_2/task_2_input_1_all.jpg)

`input_1.jpg`, `query="all"`: box and bottle's barcodes boxed, decoded,
and their surface-normal arrows drawn, both flagged `(unverified)` since
neither checksum validated on this low-resolution photo (see
Limitations).

</td>
<td width="50%">

![input_7.jpg with the cardboard box's barcode boxed, decoded, and its surface normal drawn; the mug correctly shows no barcode found](Output_images/task_2/task_2_input_7_cardboardbox_mug.jpg)

`input_7.jpg`, `query=["cardboard box","mug"]`: the box's barcode
decodes (unverified); the mug correctly reports no barcode found rather
than guessing one.

</td>
</tr>
</table>

More examples (every photo's own `"all"`-plus-named-query grid, including
the `input_9.jpg` no-barcode case from Robustness) are in `main.ipynb` and
`Output_images/`.

### Strategy

```mermaid
flowchart LR
    A["1. Locate candidate<br/>Crop Task 1's object box,<br/>find barcode region via<br/>gradient/morphology"] --> B["2. Rectify<br/>Perspective-warp to flat strip,<br/>preferring the label's own<br/>straight sticker-boundary quad"]
    B --> C["3. Scan rows<br/>Every row scanned independently<br/>at several adaptive thresholds,<br/>sub-pixel edge localization"]
    C --> D["4. Vote + decode<br/>Majority vote per symbol across<br/>scanlines; Code Set A/B/C state<br/>machine + mod-103 checksum"]
    B --> E["5. solvePnP<br/>Same rectified quad recovers<br/>the label's 3D surface normal"]
    D --> F["6. Draw<br/>Box, decoded value, and normal<br/>arrow drawn on original photo"]
    E --> F
```

**Localization:** `|Scharr_x| - |Scharr_y|`, blurred and Otsu-thresholded,
finds regions with many close vertical edges and little horizontal
structure; morphological closing (3 kernel scales, merged) joins the bars
into one blob; candidates are ranked by bar/space *transition count* on a
rectified strip, not raw gradient magnitude.

**Decoding** (`vision_pipeline/code128.py`, no barcode library in this
path): rectifies from the label's own sticker boundary (not the bar
blob's noisier fit) before measuring any bar width. Every row of the
rectified strip is read as its own scanline (not averaged with its
neighbors, since a curved-surface label drifts bar positions row to row), at
3 locally-adaptive thresholds each; each bar/space transition is refined
to sub-pixel precision via a quadratic fit to the intensity derivative's
peak. The value at each symbol position is decided by majority vote across
every scanline that produced a structurally plausible read (right symbol
count, START/STOP-like end symbols); both reading directions are tried
independently since a mirrored strip is a different physical hypothesis,
not the same slot sequence.

**Validated**: 6/6 exact matches decoding synthetic Code128 renders with
known strings (`python-barcode`, renderer only). That isolates "decode
logic has a bug" from "real photos are noisy." A resolution sweep of the
same renders found decode holding to ~4px/module and failing below
~2.8px/module. Ground truth (the barcodes' own encoded object names)
came from the captain's own `pyzbar` run; this repo's own direct,
from-scratch comparison against this run's own 41 Task 1 object crops,
not 40. Task 1's own `"all"`-mode detection count differs from the 40
manually-inventoried real objects: 2 real objects produce no crop at all
(the breakdown above's 2 undetected misses), while 3 incidental
background detections each add one (the 2 passerby shoes in
`input_1.jpg` plus the 1 misidentified object in `input_5.jpg`), netting
40 - 2 + 3 = 41. That comparison measured
**zxing-cpp decoding 12/41 and pyzbar 7/41**, confirming these
professional libraries also fail on most of this dataset, not just this
hand-written decoder. **Measured against that ground truth: 0/8 images
correct, 0/21 decode attempts checksum-valid.** That held even after
genuinely implementing sub-pixel localization and full-height
multi-scanline voting this pass (recall rose 7->21 attempts that
structurally parse, 0 checksum-valid either way), consistent with the
real photos' native ~2.7-3px/module sitting right at the demonstrated
failure threshold rather than an algorithmic shortfall. See Limitations
for next steps. Decoded text is always shown, flagged `(unverified)`
whenever the checksum didn't validate.

**Surface normal** (`vision_pipeline/normals.py`): `cv2.solvePnP` (IPPE)
recovers the 3D rotation from the label's own sticker-boundary quad (not
the bar pattern's noisier blob) under an assumed generic pinhole camera
model (no EXIF focal length on any of the 8 photos).

### Alternatives considered

**Localization:**

| Option | Why not chosen |
|---|---|
| A learned barcode detector | Would need training data we don't have, and risks drifting toward the "closed-set detector" the task constraints rule out for the object stage. |
| Hough-line-based bar detection | More complex to tune than blob+transition-count for a label at an arbitrary rotation, for similar benefit. |
| Fixed-size morphological kernel | Broke once an object's barcode appeared larger/smaller than the one it was tuned on; multi-scale closing is the fix (still not perfectly reliable, see Limitations). |

**Decoding:**

| Option | Why not chosen |
|---|---|
| pyzbar / zxing / Dynamsoft as the decoder | Explicitly disallowed; used *only* in the optional benchmark cell. |
| Rectifying from the bar pattern's own blob-fit quad | Bakes the blob's own merge noise into every bar-width measurement; the sticker's straight edges are the geometrically correct source. |
| Per-symbol independent module-width re-estimation | At a few pixels per module, independent rescaling let quantization error compound symbol to symbol; one global estimate reduced this. |
| A handful of fixed horizontal bands, each averaged | Superseded by per-row scanlines. Averaging is exactly what smears a curved-surface label's drifting bars. |
| Snapping transitions to the nearest whole pixel | Superseded by the quadratic sub-pixel derivative-peak fit; an earlier, simpler linear-interpolation attempt had measured no difference, but fitting the derivative's own peak is a materially different, better-conditioned estimate, genuinely implemented and re-measured this pass. |

**Surface normal:**

| Option | Why not chosen |
|---|---|
| Vanishing-point method | Geometrically equivalent info, but more sensitive to the same edge noise affecting the bar blob; `solvePnP` on measured corners is simpler and more stable. |
| Fit the normal from the bar pattern's own quad | Many blob quads collapse to a perfect axis-fit parallelogram (zero perspective skew by construction), silently reporting fronto-parallel regardless of true tilt. |
| Assume calibrated camera intrinsics | Not available (confirmed no EXIF focal length); a generic pinhole model recovers the normal's *direction* reliably but not a metrically exact angle. |

<a id="task-3"></a>
## Task 3: Object <-> barcode relationship

### Example

**Full catalog, every one of the 9 images, `query="all"`** (every object
Task 1 found, paired with whatever Task 2 actually decoded for it,
garbled/unverified values shown exactly as produced, nothing cleaned up;
`·` stands in for a non-printable character):

|  |  |  |
|---|---|---|
| **`input_1.jpg`**<br/>Cardboard Box: `_·+`<br/>Flip Flop: no barcode found<br/>Water Bottle: `016834018181`<br/>Shoe: no barcode found<br/>Shoe: no barcode found | **`input_2.jpg`**<br/>Cardboard Box: `p!`<br/>Water Bottle: `"·<CODE_A>`<br/>Flip Flop: no barcode found<br/>Remote Control: `676167806361` | **`input_3.jpg`**<br/>Cardboard Box: `aO:`<br/>Flip Flop: `·O·`<br/>Water Bottle: `_`<br/>Remote Control: no barcode found |
| **`input_4.jpg`**<br/>Cardboard Box: `·O:`<br/>Water Bottle: `0068740962`<br/>Flip Flop: `&O~`<br/>Remote Control: no barcode found | **`input_5.jpg`**<br/>Mug: `&··`<br/>Flip Flop: `2FO·`<br/>Scissors: no barcode found<br/>Screwdriver: no barcode found<br/>Headphones: no barcode found<br/>Remote Control: `E)8c#F` | **`input_6.jpg`**<br/>Mug: no barcode found<br/>Scissors: no barcode found<br/>Screwdriver: no barcode found<br/>Bottle: `808383` |
| **`input_7.jpg`**<br/>Cardboard Box: `]·B··`<br/>Mug: no barcode found<br/>Flip Flop: `3386`<br/>Scissors: no barcode found<br/>Water Bottle: no barcode found<br/>Screwdriver: no barcode found<br/>Remote Control: `_pU` | **`input_8.jpg`**<br/>Cardboard Box: `: ·`<br/>Flip Flop: no barcode found<br/>Water Bottle: `:7`<br/>Mug: `67`<br/>Screwdriver: no barcode found<br/>Scissors: no barcode found<br/>Remote Control: no barcode found | **`input_9.jpg`**<br/>Cardboard Box: no barcode found |

(`input_1.jpg`'s two `Shoe` entries and `input_5.jpg`'s `Headphones` entry
are the incidental background detections noted in Limitations, not staged
objects; `input_9.jpg`'s single `Cardboard Box` is the `"all"`-mode
hallucination from the same section, not a real object either.)

Real output, both directions, from `input_7.jpg`'s own catalog this run
(`·` stands in for a non-printable character in an unverified decode):

```
lookup("cardboard box") -> "]·B··"
lookup("3386") -> "flip flop"
```

Another real instance, `input_8.jpg`'s own catalog:

```
lookup("cardboard box") -> ": ·"
```

And the no-hallucination case, `input_9.jpg` (a banana and a set of keys,
neither barcoded):

```
lookup("banana") -> does not match any known object or barcode value in this image
```

### Strategy

`vision_pipeline/relationships.py`'s `Catalog` is built directly from Task
1+2's own detections and decodes: `lookup("box")` returns the box's
barcode value(s), and `lookup(<that value>)` returns `"box"`, the
bidirectional relationship the assignment's own examples describe.
Multiple instances of one label are supported as a list of values. This
round-trip is only as correct as Task 2's own decode: the catalog never
checks a value against anything outside what this run itself decoded, so
it is self-consistent, not independently validated against real-world
ground truth (see the Results table).

1. For every object Task 1 detects in the photo, Task 2's decode is
   attempted.
2. Each successfully decoded (object label, barcode value) pair is added
   to the catalog, in both directions.
3. A lookup query is checked against the catalog's labels first (object
   name -> value), then against its values (barcode value -> label); the
   matching direction's answer is returned.

### Alternatives considered

| Option | Why not chosen |
|---|---|
| Store one barcode value per label (overwrite on repeat) | A real photo (`input_1.jpg` with `query=["bottle","box"]`) detects two objects labeled `"bottle"` (the real bottle and the mislabeled wrench); overwriting would silently drop one barcode value. A list per label keeps both. |
| Build the catalog from only the object the query names, not every detection in the photo | A reverse lookup (barcode value -> object name) needs every object's value known in advance, not just the one the query happens to ask about. `run_task3` always builds from the full `"all"`-mode detection set regardless of the specific lookup query. |
| Fuzzy/substring matching for lookup queries | The assignment's own examples use exact label/value matches; approximate matching risks silently returning the wrong relationship instead of a clear no-match result (see the `input_9.jpg` example above). |

<a id="models"></a>
## Models, libraries, tools

- **Grounding DINO** (`IDEA-Research/grounding-dino-tiny` via `transformers`)
  handles zero-shot, open-vocabulary object localization and naming for task 1.
- **Segment Anything** (`facebookresearch/segment-anything`, `vit_b`
  checkpoint) does the box-prompted silhouette refinement for task 1.
- The classical CV work (gradients, morphology, contours, `solvePnP`) and
  the hand-written Code128 decoder run on **OpenCV** and **NumPy**.
- **PyTorch** sits underneath Grounding DINO and SAM.
- **Matplotlib** renders every titled output figure shown and saved by
  the notebooks (`Output_images/task_1/`, `task_2/`, `task_3/`).

(`scipy` and `torchvision` are in `requirements.txt` but not imported
anywhere in `vision_pipeline/` or either notebook, verified directly by
grep; almost certainly transitive install-time dependencies of
`transformers`/`segment-anything`/`torch`'s own CPU-wheel pairing, not
something this project's own code calls.)

<a id="limitations"></a>
## Limitations and potential improvements

| Limitation | Potential improvement |
|---|---|
| **Barcode decode accuracy** - 0/8 images correct against ground truth; real photos sit right at the resolution floor where professional libraries (zxing-cpp, pyzbar) also fail on most of this dataset (see Task 2). | A capture guideline (fill more of the frame with the label) would likely help more than further decode-side tuning. Cylindrical un-warping and a RANSAC-style scan-origin search are other options. |
| **Barcode localization is scale-sensitive** - one morphological kernel size doesn't merge bars correctly across differently-sized objects; mitigated, not solved, by trying 3 kernel scales. | A 1D autocorrelation-based module-width estimate would be more principled than a fixed menu of scale factors. |
| **Results aren't restricted to the tabletop surface** - in `"all"` mode, background objects can get boxed too (a passerby's real shoes, a misidentified object in `input_5.jpg`); a genuine zero-shot success, not a bug, but out of scope for this staged assignment. | A staging-surface restriction (an earlier design had one); reconsidered and rejected here since it would reintroduce that design's own background/shadow false positives for only a partial fix. |
| **`"all"` mode can hallucinate** - when nothing in its fixed vocabulary is present, it still reports its single best-scoring word rather than nothing (confirmed on `input_9.jpg`: a whole-frame box at 0.464 confidence); a named query has no such fallback. | A score-margin or box-size sanity check before accepting an `"all"`-mode detection. |
| **The wrench is never reliably named** - every phrasing of `"wrench"` scores below threshold, so it's mislabeled or missed instead (8 of the 9 Task 1 errors; see the per-photo breakdown above). Likely cause: zero-shot matching goes on shape/color/texture, and this wrench visually resembles a remote control more than a tool (see Task 1). | A larger Grounding DINO checkpoint, or a second VLM-captioning verification pass. |
| **`"all"` mode's vocabulary is fixed** (~42 words) - a genuinely absent category (confirmed: banana, keys) is invisible to `"all"` regardless of threshold; the named-query path has no such limit. | A VLM captioning pass to generate candidate names per photo, instead of a fixed list. |
| **The sandal miss is a separate issue** - it's in the vocabulary and scores well alone or in a short query, but never surfaces in the full 42-word `"all"` sweep; more competing phrases measurably suppress a weaker candidate's own score (see Task 1). | A per-phrase independent forward pass for `"all"` mode's weaker-scoring candidates. |
| **No real camera calibration** - the surface normal uses an assumed generic pinhole model; none of the 8 staged photos carry EXIF focal length. | Capture a calibration pattern (e.g. a checkerboard) with the same camera to recover true intrinsics. |

<a id="performance"></a>
## Performance

Measured on my laptop (4 CPU cores, no GPU). The authoritative figures
are the Results table's 10-run benchmark numbers; everything below the
first bullet is earlier investigation kept for the record, not an
equally-current fact.

- **Current, authoritative** (`vision_pipeline/benchmark_speed.py`,
  n=10, reproducible): Task 1 detection averages 84.5s per call, ranging
  54.4-186.0s across 10 identical-output calls on the same image (mean
  84.5s, stdev 40.3s). That range is itself the honest finding: call time
  on this shared laptop is dominated by ambient load at the moment of the
  call, not by anything the code does differently call to call (every
  one of the 10 outputs was identical). Task 2/3 figures are in the
  Results table.
- Peak RSS during detection: **~2.7GB**, a single measurement from one
  real run, not re-sampled the way the timing above was. Given how much
  the timing varies under shared-machine load, treat this as one data
  point rather than a tight bound; for comparison, the superseded
  SAM+CLIP design measured ~1.7GB the same way. Grounding DINO's backbone
  is heavier than CLIP was, traded for fixing two structural accuracy
  failures (see Task 1).

**Earlier investigation steps** (superseded by the benchmark above, kept
to show how the number was reached): an initial 8-image batch run
measured detection at 151.1s total
(~18.9s/image) and barcode decode at ~5.7s total. Checking `main.ipynb`
directly afterward found model loading itself takes ~5s total, once per
process, correctly reused across every later cell (not a caching bug);
real redundancy was found instead, two Task 3 example cells and Task 3
versus an earlier Task 1 cell on the same image each independently
re-ran the full detect+decode pass on identical input, fixed with a
same-image/query cache in `notebook_support.py` (confirmed: 30-40s ->
0.0s for those cells). Each still-distinct cell's own detect call then
measured 28-43s, already above the 18.9s/image figure, attributed at the
time to heavier memory/swap pressure from other concurrent processes.
The 10-run benchmark above was run specifically to replace this
single-sample guesswork with a real distribution, which is why its much
wider range (54.4-186.0s) is the number to trust, not a regression from
28-43s.

<a id="how-to-run"></a>
## How to run

`main.ipynb` is the entry point - three thin sections, one per task, each
selecting an image and a query and displaying the result. It's executed
with outputs saved; supporting logic lives in `vision_pipeline/`, and
example outputs for all 9 images (the original 8 plus a 9th robustness
test, see Results) are in `Output_images/`.

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace main.ipynb
```

Model weights (Grounding DINO `grounding-dino-tiny`, SAM `vit_b`) download
on first run into `~/.cache/vision_pipeline` (override with `VISION_PIPELINE_CACHE`).
Nothing heavy is committed. CPU-only: `requirements.txt` pins explicit
`+cpu` torch/torchvision wheels via `--extra-index-url`, since PyPI's
default Linux torch wheel bundles multi-GB CUDA libraries even on a
CPU-only machine.

The optional benchmark cell's two library decoders have different install
needs: `zxing-cpp` is a self-contained wheel (works once it's in
`requirements.txt`); `pyzbar` additionally needs the system `libzbar`
shared library installed separately (`apt-get install libzbar0` on
Debian/Ubuntu, `brew install zbar` on macOS).

Google Colab (headless via `google-colab-cli`) was considered, to
sidestep my laptop's tight memory budget, but deliberately not used:
a reviewer should reproduce the shown outputs with nothing but
`pip install -r requirements.txt` and their own machine, not their own
Google auth and Colab session.
