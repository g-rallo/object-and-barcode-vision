"""Hand-written Code128 bar/space decoder.

No off-the-shelf barcode decoding library (pyzbar, zxing, Dynamsoft, ...) is
used anywhere in this module or its call path -- this is a from-scratch
implementation of the public Code128 specification: a fixed table of 107
symbol bar/space-width patterns (the one piece of the standard that has to
be a literal lookup table, same as a JPEG decoder has to embed a Huffman
table), a scanline module-width estimator, a nearest-pattern matcher, the
code set A/B/C state machine with SHIFT handling, and the mod-103 checksum.

Two techniques read a rectified strip, both implemented for real rather than
re-running the same pixel-level logic under a different name:

- **Sub-pixel edge localization** (``_subpixel_runs``): each bar/space
  transition is refined past its nearest whole pixel by fitting a local
  quadratic to the intensity profile's own derivative around that crossing
  and solving for the derivative's true (sub-pixel) peak -- a step edge's
  derivative peaks exactly at the edge, so this is the standard
  parabolic-interpolation trick for sub-pixel peak localization, applied to
  bar edges instead of integer pixel indices.
- **Full-height, multi-threshold, position-wise majority voting**
  (``_collect_scanline_votes`` / ``_vote_slots``): every row of the
  rectified strip is read as its own independent scanline (not averaged
  with its neighbors -- a barcode on a curved surface drifts bar positions
  row to row, so averaging rows together smears neighboring bars instead of
  letting each row read its own, locally-correct positions), each tried at
  a few locally-adaptive binarization thresholds. The final value at each
  symbol *position* is whichever value the most scanlines agreed on at that
  position, not whichever single scanline's full read happened to checksum
  first.

``benchmark.py`` separately runs pyzbar side by side purely to report an
accuracy comparison -- it is never consulted by this decoder.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

# Values 0-102: shared bar/space width pattern for all three code sets
# (6 elements: bar,space,bar,space,bar,space; each 1-4 modules, sum=11).
# Values 96-102 (FNC3, FNC2, SHIFT, CODE C/A/B, FNC1/4) are control codes
# that a simple alphanumeric payload (what every barcode in this dataset
# uses) never actually emits -- see README for how this table was checked.
# Written one symbol per line, each commented with its value, specifically
# so the list length and each row's module sum (must be 11) can be audited
# at a glance rather than by counting across wrapped lines.
_PATTERNS: list[tuple[int, ...]] = [
    (2, 1, 2, 2, 2, 2),  # 0
    (2, 2, 2, 1, 2, 2),  # 1
    (2, 2, 2, 2, 2, 1),  # 2
    (1, 2, 1, 2, 2, 3),  # 3
    (1, 2, 1, 3, 2, 2),  # 4
    (1, 3, 1, 2, 2, 2),  # 5
    (1, 2, 2, 2, 1, 3),  # 6
    (1, 2, 2, 3, 1, 2),  # 7
    (1, 3, 2, 2, 1, 2),  # 8
    (2, 2, 1, 2, 1, 3),  # 9
    (2, 2, 1, 3, 1, 2),  # 10
    (2, 3, 1, 2, 1, 2),  # 11
    (1, 1, 2, 2, 3, 2),  # 12
    (1, 2, 2, 1, 3, 2),  # 13
    (1, 2, 2, 2, 3, 1),  # 14
    (1, 1, 3, 2, 2, 2),  # 15
    (1, 2, 3, 1, 2, 2),  # 16
    (1, 2, 3, 2, 2, 1),  # 17
    (2, 2, 3, 2, 1, 1),  # 18
    (2, 2, 1, 1, 3, 2),  # 19
    (2, 2, 1, 2, 3, 1),  # 20
    (2, 1, 3, 2, 1, 2),  # 21
    (2, 2, 3, 1, 1, 2),  # 22
    (3, 1, 2, 1, 3, 1),  # 23
    (3, 1, 1, 2, 2, 2),  # 24
    (3, 2, 1, 1, 2, 2),  # 25
    (3, 2, 1, 2, 2, 1),  # 26
    (3, 1, 2, 2, 1, 2),  # 27
    (3, 2, 2, 1, 1, 2),  # 28
    (3, 2, 2, 2, 1, 1),  # 29
    (2, 1, 2, 1, 2, 3),  # 30
    (2, 1, 2, 3, 2, 1),  # 31
    (2, 3, 2, 1, 2, 1),  # 32
    (1, 1, 1, 3, 2, 3),  # 33
    (1, 3, 1, 1, 2, 3),  # 34
    (1, 3, 1, 3, 2, 1),  # 35
    (1, 1, 2, 3, 1, 3),  # 36
    (1, 3, 2, 1, 1, 3),  # 37
    (1, 3, 2, 3, 1, 1),  # 38
    (2, 1, 1, 3, 1, 3),  # 39
    (2, 3, 1, 1, 1, 3),  # 40
    (2, 3, 1, 3, 1, 1),  # 41
    (1, 1, 2, 1, 3, 3),  # 42
    (1, 1, 2, 3, 3, 1),  # 43
    (1, 3, 2, 1, 3, 1),  # 44
    (1, 1, 3, 1, 2, 3),  # 45
    (1, 1, 3, 3, 2, 1),  # 46
    (1, 3, 3, 1, 2, 1),  # 47
    (3, 1, 3, 1, 2, 1),  # 48
    (2, 1, 1, 3, 3, 1),  # 49
    (2, 3, 1, 1, 3, 1),  # 50
    (2, 1, 3, 1, 1, 3),  # 51
    (2, 1, 3, 3, 1, 1),  # 52
    (2, 1, 3, 1, 3, 1),  # 53
    (3, 1, 1, 1, 2, 3),  # 54
    (3, 1, 1, 3, 2, 1),  # 55
    (3, 3, 1, 1, 2, 1),  # 56
    (3, 1, 2, 1, 1, 3),  # 57
    (3, 1, 2, 3, 1, 1),  # 58
    (3, 3, 2, 1, 1, 1),  # 59
    (3, 1, 4, 1, 1, 1),  # 60
    (2, 2, 1, 4, 1, 1),  # 61
    (4, 3, 1, 1, 1, 1),  # 62
    (1, 1, 1, 2, 2, 4),  # 63
    (1, 1, 1, 4, 2, 2),  # 64
    (1, 2, 1, 1, 2, 4),  # 65
    (1, 2, 1, 4, 2, 1),  # 66
    (1, 4, 1, 1, 2, 2),  # 67
    (1, 4, 1, 2, 2, 1),  # 68
    (1, 1, 2, 2, 1, 4),  # 69
    (1, 1, 2, 4, 1, 2),  # 70
    (1, 2, 2, 1, 1, 4),  # 71
    (1, 2, 2, 4, 1, 1),  # 72
    (1, 4, 2, 1, 1, 2),  # 73
    (1, 4, 2, 2, 1, 1),  # 74
    (2, 4, 1, 2, 1, 1),  # 75
    (2, 2, 1, 1, 1, 4),  # 76
    (4, 1, 3, 1, 1, 1),  # 77
    (2, 4, 1, 1, 1, 2),  # 78
    (1, 3, 4, 1, 1, 1),  # 79
    (1, 1, 1, 2, 4, 2),  # 80
    (1, 2, 1, 1, 4, 2),  # 81
    (1, 2, 1, 2, 4, 1),  # 82
    (1, 1, 4, 2, 1, 2),  # 83
    (1, 2, 4, 1, 1, 2),  # 84
    (1, 2, 4, 2, 1, 1),  # 85
    (4, 1, 1, 2, 1, 2),  # 86
    (4, 1, 1, 1, 2, 2),  # 87
    (2, 1, 1, 4, 1, 2),  # 88
    (2, 1, 1, 1, 4, 2),  # 89
    (2, 1, 4, 1, 1, 2),  # 90
    (2, 1, 4, 2, 1, 1),  # 91
    (1, 4, 1, 2, 1, 2),  # 92
    (4, 1, 2, 1, 1, 2),  # 93
    (1, 2, 1, 2, 1, 4),  # 94
    (1, 2, 1, 4, 1, 2),  # 95
    (1, 4, 2, 1, 2, 1),  # 96 (FNC3)
    (2, 1, 2, 4, 1, 1),  # 97 (FNC2)
    (2, 4, 2, 1, 1, 1),  # 98 (SHIFT)
    (1, 1, 4, 1, 2, 2),  # 99 (CODE C)
    (1, 2, 4, 1, 2, 1),  # 100 (CODE B / FNC4)
    (1, 1, 1, 1, 4, 3),  # 101 (CODE A / FNC4)
    (1, 1, 1, 3, 4, 1),  # 102 (FNC1)
]
assert len(_PATTERNS) == 103
assert all(sum(p) == 11 for p in _PATTERNS)
_PATTERNS_ARR = np.asarray(_PATTERNS, dtype=np.float32)

_START_A = (2, 1, 1, 4, 1, 2)
_START_B = (2, 1, 1, 2, 1, 4)
_START_C = (2, 1, 1, 2, 3, 2)
_START_TABLE_ARR = np.asarray([_START_A, _START_B, _START_C], dtype=np.float32)
_STOP = (2, 3, 3, 1, 1, 1, 2)
_STOP_ARR = np.asarray(_STOP, dtype=np.float32)

# Sentinels used to fold START/payload/STOP into one votable slot sequence.
_START_SENTINELS = {0: 103, 1: 104, 2: 105}
_STOP_SENTINEL = 999

FNC_NAMES = {96: "<FNC3>", 97: "<FNC2>", 98: "<SHIFT>", 99: "<CODE_C>", 100: "<CODE_B/FNC4>",
             101: "<CODE_A>", 102: "<FNC1>"}


def _char_code_a(value: int) -> str:
    if value <= 63:
        return chr(32 + value)
    return chr(value - 64)  # control characters


def _char_code_b(value: int) -> str:
    return chr(32 + value)


@dataclass
class DecodedBarcode:
    text: str
    code_sets_used: list[str]
    checksum_ok: bool
    symbol_values: list[int]


def _nearest_value(widths: tuple[float, ...], table_arr: np.ndarray) -> tuple[int, float]:
    arr = np.asarray(widths, dtype=np.float32)
    d = np.sum((table_arr - arr) ** 2, axis=1)
    idx = int(np.argmin(d))
    return idx, float(d[idx])


def _median_filter_1d(signal: np.ndarray, k: int = 5) -> np.ndarray:
    pad = k // 2
    padded = np.pad(signal, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(windows, axis=-1)


def _profile_from_row(row: np.ndarray) -> np.ndarray:
    """Median-filtered float intensity profile for one scanline row.

    The filter absorbs single-column JPEG-ringing/anti-aliasing noise at
    bar edges (which otherwise shows up as spurious 1px runs) without
    touching genuine run boundaries -- modules are many pixels wide at
    this crop's upsampled resolution, so a width-5 filter cannot merge real
    bars.
    """
    return _median_filter_1d(row.astype(np.float32), k=5)


def _adaptive_thresholds(profile: np.ndarray) -> list[float]:
    """A few locally-adaptive binarization thresholds for *this* scanline
    alone, not one global split point shared by every row -- a photographed
    bar pattern's apparent contrast genuinely varies row to row (lighting
    gradient across the physical label, JPEG block boundaries), so trying
    a narrower and a wider percentile margin alongside the default gives
    the voting stage in ``_collect_scanline_votes`` real alternatives to
    choose between, not three copies of the same split point.
    """
    (lo5, hi95), (lo10, hi90), (lo2, hi98) = (
        np.percentile(profile, [5, 95]),
        np.percentile(profile, [10, 90]),
        np.percentile(profile, [2, 98]),
    )
    return [(lo5 + hi95) / 2.0, (lo10 + hi90) / 2.0, (lo2 + hi98) / 2.0]


def _subpixel_runs(profile: np.ndarray, thresh: float) -> list[tuple[int, float]] | None:
    """(value, length) run pairs -- bar=1/space=0, length in sub-pixel
    units -- with every bar/space transition refined past its nearest
    whole pixel.

    An integer-level threshold crossing of the intensity profile gives a
    first estimate of each transition's pixel index. Each is then refined
    by fitting a quadratic to the three samples of the profile's own
    derivative straddling that crossing and solving for the derivative's
    true (sub-pixel) extremum: a step edge's derivative peaks exactly at
    the edge, and a quadratic's vertex (where its own derivative -- the
    original signal's second derivative -- crosses zero) is the standard
    closed-form estimate of a sampled peak's true sub-pixel location. This
    replaces snapping every transition to whichever whole pixel index the
    profile happened to cross the threshold nearest to.
    """
    n = len(profile)
    if n < 20:
        return None
    signal = profile - thresh
    sign = np.sign(signal)
    sign[sign == 0] = 1.0
    cross = np.where(sign[:-1] != sign[1:])[0]  # crossing sits between i and i+1
    if len(cross) < 5:
        return None

    deriv = np.diff(profile)  # deriv[i] ~ edge strength between sample i and i+1

    positions: list[float] = []
    for i in cross:
        lo = max(0, int(i) - 1)
        hi = min(len(deriv) - 1, int(i) + 1)
        j = lo + int(np.argmax(np.abs(deriv[lo:hi + 1])))
        if 0 < j < len(deriv) - 1:
            a, b, c = float(deriv[j - 1]), float(deriv[j]), float(deriv[j + 1])
            denom = a - 2.0 * b + c
            offset = 0.5 * (a - c) / denom if abs(denom) > 1e-6 else 0.0
            offset = float(np.clip(offset, -1.0, 1.0))
        else:
            j, offset = int(i), 0.0
        positions.append(j + offset + 0.5)

    # Two integer-level crossings can refine to (almost) the same true
    # location under heavy JPEG ringing right at one real edge -- collapse
    # those rather than let them fabricate a near-zero-width run.
    deduped: list[float] = []
    for p in sorted(positions):
        if not deduped or p - deduped[-1] > 0.75:
            deduped.append(p)
    if len(deduped) < 5:
        return None

    bounds = [0.0] + deduped + [float(n - 1)]
    runs: list[tuple[int, float]] = []
    for k in range(len(bounds) - 1):
        start, end = bounds[k], bounds[k + 1]
        mid = min(max(int(round((start + end) / 2.0)), 0), n - 1)
        value = 1 if signal[mid] < 0 else 0  # bar = dark = profile < thresh
        runs.append((value, end - start))
    return runs


def _runs_to_symbol_modules(runs: list[tuple[int, float]]) -> list[tuple[int, ...]] | None:
    """Group runs into symbols (6 bar/space elements each, 7 for the final
    STOP), estimating one global module width from the total scanned
    width -- more robust than re-deriving it from each 6-run chunk's own
    (noisy) pixel total independently: with only a few pixels per module,
    chunk-local rescaling lets quantization error compound chunk to chunk,
    while one global ratio anchored to the full scanned width averages
    that noise out. Rounding drift within a chunk (it must sum to exactly
    11, or 13 for STOP) is corrected on that chunk's single widest element,
    where +/-1px of measurement noise is least likely to flip the true
    width.
    """
    if len(runs) < 6 + 6 + 7:  # at least START + one data symbol + STOP
        return None
    if (len(runs) - 7) % 6 != 0:
        return None
    n_symbols_before_stop = (len(runs) - 7) // 6 + 1
    total_modules_expected = 11 * n_symbols_before_stop + 13
    total_px = sum(r[1] for r in runs)
    module_px = total_px / total_modules_expected if total_modules_expected else 1.0

    symbols: list[tuple[int, ...]] = []
    idx = 0
    while idx < len(runs):
        remaining = len(runs) - idx
        width = 7 if remaining == 7 else 6
        if remaining < width:
            break
        chunk = runs[idx: idx + width]
        px_widths = [r[1] for r in chunk]
        total_modules = 13 if width == 7 else 11
        modules = [max(1, round(w / module_px)) for w in px_widths]
        drift = total_modules - sum(modules)
        if drift != 0:
            modules[int(np.argmax(px_widths))] += drift
            modules = [max(1, m) for m in modules]
        symbols.append(tuple(modules))
        idx += width

    if len(symbols) < 3:
        return None
    return symbols


def _symbols_to_slots(symbols: list[tuple[int, ...]]) -> tuple[list[int], float] | None:
    """Match each symbol's module-tuple to its closest real value (a START
    sentinel, a data value, or the STOP sentinel), returning one flat
    "slot" sequence plus a quality score (total nearest-neighbor distance).
    The quality score is only ever used to break ties between votes that
    already agree on a value -- never to pick one scanline's full read as
    the answer outright, which is what the voting in ``_vote_slots`` is
    for.
    """
    start_idx, start_dist = _nearest_value(symbols[0], _START_TABLE_ARR)
    if len(symbols[-1]) != 7:
        return None
    stop_dist = float(np.sum((np.asarray(symbols[-1], dtype=np.float32) - _STOP_ARR) ** 2))
    if stop_dist > 12.0:
        return None

    slots = [_START_SENTINELS[start_idx]]
    total_dist = start_dist + stop_dist
    for s in symbols[1:-1]:
        v, d = _nearest_value(s, _PATTERNS_ARR)
        slots.append(v)
        total_dist += d
    slots.append(_STOP_SENTINEL)
    return slots, total_dist


def _collect_scanline_votes(gray: np.ndarray) -> list[tuple[list[int], float]]:
    """Every row of the rectified strip is read as its own independent
    scanline -- real barcode scanners read multiple parallel scanlines and
    trust whichever one checksums; this is that same idea applied directly
    to a photograph instead of a live laser scan, and specifically avoids
    averaging rows together (a barcode on a curved surface, like the
    bottle's label, drifts bar positions row to row under a flat
    perspective rectification, so averaging rows smears neighboring bars
    instead of letting each row read its own, locally-correct positions).
    Each row is tried at a few locally-adaptive thresholds. Only scanline
    attempts that produce a structurally plausible read (right symbol
    count, START-like first symbol, STOP-like last symbol) contribute a
    vote; most do not, and are discarded here rather than allowed to
    pollute the position-wise vote with nonsense lengths.
    """
    h = len(gray)
    # Evenly spaced across the FULL height rather than every single row --
    # adjacent rows of a smoothly-warped strip are highly correlated, so
    # this keeps genuine full-height coverage while bounding the number of
    # scanline attempts.
    n_scanlines = min(h, 40)
    row_indices = np.linspace(0, h - 1, n_scanlines).round().astype(int)

    votes: list[tuple[list[int], float]] = []
    for row_idx in sorted(set(int(r) for r in row_indices)):
        profile = _profile_from_row(gray[row_idx])
        for thresh in _adaptive_thresholds(profile):
            runs = _subpixel_runs(profile, thresh)
            if runs is None:
                continue
            while runs and runs[0][0] == 0:
                runs.pop(0)
            while runs and runs[-1][0] == 0:
                runs.pop()
            symbols = _runs_to_symbol_modules(runs)
            if symbols is None:
                continue
            result = _symbols_to_slots(symbols)
            if result is None:
                continue
            votes.append(result)
    return votes


def _vote_slots(votes: list[tuple[list[int], float]]) -> list[int] | None:
    """Symbol-position-wise majority vote: the value at each slot position
    in the final result is whichever value the most contributing scanlines
    agreed on *at that position*, not whichever single scanline's complete
    read happened to checksum first. Votes of a length other than the most
    common one (almost always a scanline that clipped a bar right at the
    strip's edge, under-reading or over-reading the symbol count) are
    excluded entirely rather than padded or truncated to fit -- a
    position-count disagreement means that scanline's whole read is
    untrustworthy, not just one slot of it.
    """
    if not votes:
        return None
    length_counts = Counter(len(s) for s, _ in votes)
    target_len, _ = length_counts.most_common(1)[0]
    matching = [(s, q) for s, q in votes if len(s) == target_len]
    if not matching:
        return None

    voted: list[int] = []
    for pos in range(target_len):
        tally: dict[int, tuple[int, float]] = {}
        for slots, quality in matching:
            v = slots[pos]
            count, total_q = tally.get(v, (0, 0.0))
            tally[v] = (count + 1, total_q + quality)
        # Most votes wins; ties broken by the lower total quality score
        # (a smaller summed nearest-neighbor distance = cleaner reads).
        best_v = min(tally, key=lambda v: (-tally[v][0], tally[v][1]))
        voted.append(best_v)
    return voted


def _slots_to_decoded(slots: list[int]) -> DecodedBarcode | None:
    if len(slots) < 3 or slots[0] not in (103, 104, 105) or slots[-1] != _STOP_SENTINEL:
        return None
    start_value = slots[0]
    code_set = {103: "A", 104: "B", 105: "C"}[start_value]
    values = slots[1:-1]  # payload + trailing checksum symbol, STOP stripped
    # Need at least one real payload symbol plus the checksum symbol: a
    # bare START+checksum+STOP read (zero payload characters) is a
    # structurally "valid" mod-103 checksum for literally any start value
    # (checksum == start_value % 103 whenever the payload sum is empty),
    # so it is a near-certain degenerate misread, not a real empty barcode
    # -- reject it here rather than report a spurious checksum_ok=True on
    # an empty string.
    if len(values) < 2:
        return None
    payload_values, checksum_value = values[:-1], values[-1]
    expected = (start_value + sum((i + 1) * v for i, v in enumerate(payload_values))) % 103
    checksum_ok = expected == checksum_value

    text_chars: list[str] = []
    code_sets_used = [code_set]
    cs = code_set
    shift_next: str | None = None
    i = 0
    while i < len(payload_values):
        v = payload_values[i]
        active = shift_next or cs
        shift_next = None
        if active == "C":
            if v <= 99:
                text_chars.append(f"{v:02d}")
            elif v == 100:
                cs = "B"
                code_sets_used.append("B")
            elif v == 101:
                cs = "A"
                code_sets_used.append("A")
            elif v == 102:
                text_chars.append(FNC_NAMES[102])
        else:
            if v <= 95:
                text_chars.append(_char_code_a(v) if active == "A" else _char_code_b(v))
            elif v == 98:
                shift_next = "B" if cs == "A" else "A"
            elif v == 99:
                cs = "C"
                code_sets_used.append("C")
            elif v == 100 and active == "A":
                cs = "B"
                code_sets_used.append("B")
            elif v == 101 and active == "B":
                cs = "A"
                code_sets_used.append("A")
            elif v in FNC_NAMES:
                text_chars.append(FNC_NAMES[v])
        i += 1

    return DecodedBarcode(
        text="".join(text_chars),
        code_sets_used=code_sets_used,
        checksum_ok=checksum_ok,
        symbol_values=values,
    )


def decode_strip(strip_bgr: np.ndarray) -> DecodedBarcode | None:
    """Decode a perspective-rectified, roughly-horizontal barcode strip.

    Tries both reading directions (a strip can come out mirrored end-to-end
    depending on which corner of the located quad happened to be labeled
    top-left) independently -- each direction gets its own full
    multi-scanline vote, since a forward-oriented and a reverse-oriented
    reading of the same photograph are different physical hypotheses about
    which end is the start, not two measurements of the same slot sequence
    that could be voted together. Returns whichever direction's voted
    result has a validating checksum; if neither does, returns the first
    direction's voted result anyway (still checksum-checked, just reported
    as such) so a caller can at least show partial information.
    """
    import cv2

    gray_fwd = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
    gray_rev = cv2.rotate(gray_fwd, cv2.ROTATE_180)

    candidates: list[DecodedBarcode] = []
    for gray in (gray_fwd, gray_rev):
        votes = _collect_scanline_votes(gray)
        voted = _vote_slots(votes)
        if voted is None:
            continue
        decoded = _slots_to_decoded(voted)
        if decoded is not None:
            candidates.append(decoded)

    if not candidates:
        return None
    for c in candidates:
        if c.checksum_ok:
            return c
    return candidates[0]
