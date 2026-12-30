import os
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import negpy_core
import numpy as np

from negpy.domain.tokens import composite_token
from negpy.features.rgbscan.models import RgbScanConfig, is_rgb_triplet

# Channel indices, matching the demosaiced RGB axis order.
RED, GREEN, BLUE = 0, 1, 2

# Estimate translation at this width then scale up: cheaper and denoises the FFT peak.
_EST_WIDTH = 1024

# Registration: the most windows down and across, and a window's least share of agreeing phase times its
# width. Then the fewest windows that make a fit, and the share of them all that makes a fit sure.
_FIT_ROWS, _FIT_COLS = 8, 12
_MIN_STRENGTH = 16.0
_MIN_WINDOWS = 9
_SURE_SHARE = 1 / 3
# How far a fit may lie from the whole frame's shift, in pixels at the width where that shift is read.
_MAX_GAP = 0.3
# What is added to a 0-1 sample before its logarithm, and the largest median error (px) of a fit to trust.
_LOG_FLOOR = 5e-4
_MAX_SPREAD = 0.5

# Scene signature: block-averaged mosaic, this many blocks wide.
_SIG_WIDTH = 96
# Score only this fraction of the frame. The holder, the rebate and the copy-stand
# background outside it are identical in every exposure of every frame, so scoring
# the whole capture correlates two unrelated scenes on their shared surround.
_SIG_INTERIOR = 0.6
# Signal floor before the log, in raw levels. Block averages this low carry no structure,
# only read noise, and without a floor the log turns it into the loudest edges in the map.
_SIG_FLOOR = 1.0
# Floor a triplet's three exposures must clear. A backstop, not the discriminator:
# how well one scene scores across channels varies with how much texture it has, so
# no single value separates a real triplet from a confusable one on every roll. The
# ranking test does that. This only has to reject the unrelated, which is what a
# folder too small for a ranking to mean anything falls back on. Set well under the
# weakest real triplet rather than just under the strongest confusable one: a folder
# large enough to hold a confuser is also large enough for the ranking to catch it.
MIN_TRIPLET_AFFINITY = 0.25

# Capture stamps are whole seconds, so a gap between two of them is known only to within this.
_STAMP_STEP = 1.0
_EPOCH = datetime(1970, 1, 1)

# Strongest channel over the next, above which a file was lit by one narrowband color.
# Well clear of both: white light leaves the three channels within a small factor,
# while a red, green or blue exposure puts one of them several times ahead.
_NARROWBAND_DOMINANCE = 2.0


@dataclass(frozen=True)
class Triplet:
    """One RGB-scan frame: the three exposures assigned to R/G/B channels."""

    red: str
    green: str
    blue: str
    ok: bool  # False when the chunk didn't classify to one of each channel, or didn't agree.


@dataclass(frozen=True)
class FrameProbe:
    """One file's classification evidence, from a single raw read."""

    means: Tuple[float, float, float]
    signature: np.ndarray


def classify_channel(means: Sequence[float]) -> int:
    """Dominant channel of an (R, G, B) mean triple. Narrowband light makes this unambiguous."""
    return int(np.argmax(means[:3]))


def _channel_means(mosaic: np.ndarray, colors: np.ndarray, black: float) -> Tuple[float, float, float]:
    # color_desc is RGBG: 0=R, 1=G, 2=B, 3=second green.
    return negpy_core.channel_means(
        np.ascontiguousarray(mosaic, dtype=np.float32), np.ascontiguousarray(colors, dtype=np.uint8), float(black)
    )


def _tile_channel_means(mosaic: np.ndarray, tile: np.ndarray, black: float) -> Tuple[float, float, float]:
    """Exact per-CFA-channel means straight off an integer mosaic and its repeating CFA tile,
    avoiding both the full-sensor float32 copy and rawpy's full-sensor raw_colors_visible build."""
    th, tw = tile.shape
    sums = [0, 0, 0]
    counts = [0, 0, 0]
    for r in range(th):
        for c in range(tw):
            code = int(tile[r, c])
            grp = 1 if code in (1, 3) else (0 if code == 0 else (2 if code == 2 else -1))
            if grp >= 0:
                sub = mosaic[r::th, c::tw]
                sums[grp] += int(sub.sum(dtype=np.uint64))
                counts[grp] += sub.size
    return (
        (sums[0] / counts[0] - black) if counts[0] else 0.0,
        (sums[1] / counts[1] - black) if counts[1] else 0.0,
        (sums[2] / counts[2] - black) if counts[2] else 0.0,
    )


def _scene_signature(mosaic: np.ndarray, black: float) -> np.ndarray:
    """Edge structure of the frame interior, as a z-scored gradient map of density.

    Block-averaged straight off the mosaic: at this scale a whole CFA cell per block
    reads as luminance, so no demosaic is needed. The gradient is taken in log space
    on the black-subtracted signal, because a linear gradient weights each edge by the
    local level: one scene then measures differently in a bright exposure and a dark
    one, and a triplet's blue exposure sits several stops below its red.
    """
    h, w = mosaic.shape[:2]
    block = max(2, (w // _SIG_WIDTH) & ~1)  # even, so every block covers whole CFA cells
    hh, ww = (h // block) * block, (w // block) * block
    if hh < block or ww < block:
        return np.zeros((1, 1), dtype=np.float32)
    if np.issubdtype(mosaic.dtype, np.integer):
        small = (
            mosaic[:hh, :ww].reshape(hh // block, block, ww // block, block).sum(axis=(1, 3), dtype=np.uint64).astype(np.float64)
            / (block * block)
            - black
        )
    else:
        small = mosaic[:hh, :ww].reshape(hh // block, block, ww // block, block).mean(axis=(1, 3)) - black

    sh, sw = small.shape
    dh, dw = int(sh * (1.0 - _SIG_INTERIOR) / 2), int(sw * (1.0 - _SIG_INTERIOR) / 2)
    interior = small[dh : sh - dh, dw : sw - dw]

    gy, gx = np.gradient(np.log(np.clip(interior, _SIG_FLOOR, None)))
    return _zscore(np.hypot(gx, gy)).astype(np.float32)


def _zscore(a: np.ndarray) -> np.ndarray:
    centered = a - a.mean()
    sd = float(centered.std())
    return centered / sd if sd > 0 else centered


def frame_affinity(a: np.ndarray, b: np.ndarray) -> float:
    """How much two signatures look like the same frame. 1 is identical, 0 unrelated."""
    if a is None or b is None or a.shape != b.shape or a.size == 0:
        return 0.0
    return float((a * b).sum() / a.size)


def probe_frame(path: str) -> FrameProbe:
    """Classification means and scene signature, from one read of the raw."""
    import rawpy

    with rawpy.imread(path) as raw:
        mosaic = raw.raw_image_visible
        black = float(np.mean(raw.black_level_per_channel))
        pattern = getattr(raw, "raw_pattern", None)
        if pattern is not None and pattern.size > 0 and mosaic.ndim == 2 and np.issubdtype(mosaic.dtype, np.integer):
            th, tw = pattern.shape
            top, left = int(raw.sizes.top_margin), int(raw.sizes.left_margin)
            tile = np.array([[raw.raw_color(top + r, left + c) for c in range(tw)] for r in range(th)], dtype=np.uint8)
            means = _tile_channel_means(mosaic, tile, black)
        else:
            means = _channel_means(mosaic.astype(np.float32, copy=False), raw.raw_colors_visible, black)
        return FrameProbe(means=means, signature=_scene_signature(mosaic, black))


def probe_channel_means(path: str) -> Tuple[float, float, float]:
    """Black-subtracted per-Bayer-color means, without demosaicing (cheap classification probe)."""
    return probe_frame(path).means


def channel_dominance(means: Sequence[float]) -> float:
    """How far the strongest channel stands above the next. Narrowband light puts one
    channel far ahead; light that carries all three leaves them close together."""
    ordered = sorted(means[:3], reverse=True)
    return ordered[0] / ordered[1] if ordered[1] > 0 else float("inf")


def looks_narrowband(all_means: Sequence[Sequence[float]]) -> bool:
    """Whether a folder was shot one color at a time.

    Separates a trichrome folder that failed to group from a folder of ordinary scans
    that RGB Scan should never have been applied to — a distinction worth making,
    because the first needs explaining and the second needs turning off. The median,
    so a few odd frames do not decide it.
    """
    if not all_means:
        return False
    ratios = sorted(channel_dominance(means) for means in all_means)
    return ratios[len(ratios) // 2] >= _NARROWBAND_DOMINANCE


def capture_timestamp(path: str) -> str:
    """The file's stated capture time, or empty when it states none."""
    from negpy.features.metadata.exif_read import extract_scan_from_exif
    from negpy.infrastructure.loaders.helpers import read_exif_from_file

    exif = read_exif_from_file(path)
    return extract_scan_from_exif(exif).datetime_original if exif else ""


def capture_ordered(paths: Sequence[str], times: Dict[str, str]) -> List[str]:
    """``paths`` in capture order, or unchanged when any file states no capture time.

    Chunking assumes the list runs in the order the exposures were shot. A filename
    only carries that order by convention, and a convention that sorts the color word
    above the frame number groups a roll by color instead. The clock is the thing that
    actually records it. All or nothing: ordering some files by time and the rest by
    name interleaves two sequences and chunks worse than either alone. The filename
    breaks ties, since a whole-second stamp cannot separate one burst.
    """
    if not paths or any(not times.get(path) for path in paths):
        return list(paths)
    return sorted(paths, key=lambda path: (times[path], os.path.basename(path).lower()))


def capture_seconds(stamp: str) -> Optional[float]:
    """A capture stamp as seconds on the camera's own clock, or None when it does not parse.
    No timezone: a local-time conversion fails before 1970 on Windows and moves gaps across a DST change."""
    try:
        return (datetime.strptime(stamp.strip(), "%Y-%m-%d %H:%M:%S") - _EPOCH).total_seconds()
    except (ValueError, OverflowError):
        return None


def _tight_in_time(items: Sequence[Tuple[str, int]], start: int, seconds: Dict[str, float]) -> bool:
    """Whether the chunk at ``start`` was shot in one burst, set apart from the shots on each side.

    The three exposures of a frame follow each other within seconds; the next frame needs the
    film to advance. Every gap inside the chunk must be at most half the gap to its neighbors,
    with each gap taken at its worst within the stamp's whole-second rounding.
    """
    chunk = [path for path, _ in items[start : start + 3]]
    if len(chunk) != 3 or any(path not in seconds for path in chunk):
        return False
    first, middle, last = (seconds[path] for path in chunk)
    inner = max(middle - first, last - middle)
    outer = []
    if start > 0 and items[start - 1][0] in seconds:
        outer.append(first - seconds[items[start - 1][0]])
    if start + 3 < len(items) and items[start + 3][0] in seconds:
        outer.append(seconds[items[start + 3][0]] - last)
    return bool(outer) and 2 * (inner + _STAMP_STEP) <= min(outer) - _STAMP_STEP


def _affinity_lookup(paths: Sequence[str], signatures: Dict[str, np.ndarray]) -> Callable[[str, str], float]:
    """An ``(a, b) -> affinity`` callable over ``paths``.

    Signatures are z-scored, so their affinity is a dot product over the element
    count, and the whole pairwise matrix is one product. Mixed signature shapes (two
    cameras in one folder) have no common matrix, so those fall back to pairwise.
    """
    if paths and len({signatures[p].shape for p in paths}) == 1:
        index = {p: i for i, p in enumerate(paths)}
        rows = np.stack([signatures[p].ravel() for p in paths]).astype(np.float32)
        matrix = (rows / np.sqrt(rows.shape[1])) @ (rows / np.sqrt(rows.shape[1])).T
        return lambda a, b: float(matrix[index[a], index[b]])
    return lambda a, b: frame_affinity(signatures[a], signatures[b])


def _mutual_best(triplet: Triplet, pools: Dict[int, List[str]], affinity: Callable[[str, str], float]) -> bool:
    """Whether each exposure finds the other two when it searches the whole folder for
    its best partner in each other channel.

    A ranking, not a score, so it is unaffected by a roll whose affinities all run low.
    It needs candidates to rank: with one file per channel every member is trivially
    its own best match, and only the floor stands between that and any three files.
    """
    members = (triplet.red, triplet.green, triplet.blue)
    for channel, member in enumerate(members):
        for want in (RED, GREEN, BLUE):
            if want == channel:
                continue
            pool = pools.get(want)
            if not pool or max(pool, key=lambda q: affinity(member, q)) != members[want]:
                return False
    return True


def triplet_affinity(triplet: Triplet, signatures: Dict[str, np.ndarray]) -> Optional[float]:
    """Weakest pairwise agreement among a triplet's three exposures, or None when any
    signature is missing. The weakest pair, because one intruder must sink the chunk."""
    sigs = [signatures.get(p) for p in (triplet.red, triplet.green, triplet.blue)]
    if any(sig is None for sig in sigs):
        return None
    return min(
        frame_affinity(sigs[0], sigs[1]),
        frame_affinity(sigs[0], sigs[2]),
        frame_affinity(sigs[1], sigs[2]),
    )


def group_triplets(
    items: Sequence[Tuple[str, int]],
    signatures: Optional[Dict[str, np.ndarray]] = None,
    min_affinity: float = MIN_TRIPLET_AFFINITY,
    seconds: Optional[Dict[str, float]] = None,
) -> List[Triplet]:
    """Group classified files into consecutive triplets.

    ``items`` is ``[(path, channel), ...]`` already sorted into capture order. Files
    are chunked in threes; within a chunk each file is placed by its dominant channel,
    so the order inside a chunk does not matter. A chunk that doesn't yield exactly one
    of each channel, or a short trailing chunk, is returned best-effort with ``ok=False``.

    With ``signatures``, a chunk must also agree on what it shows. One of each channel
    is too weak a test on its own: a list off by one file still yields one of each, from
    two different frames, and would otherwise merge silently. Two tests apply, because
    they fail in different places — the three must each be the others' best match in the
    folder, and must clear ``min_affinity``. A chunk with a missing signature keeps the
    membership-only verdict rather than being rejected unseen.

    With ``seconds`` (capture time per path), a chunk shot in one burst apart from its neighbors
    skips the ranking: frames that look alike rank each other's exposures above its own.
    """
    known = [path for path, _ in items if signatures and path in signatures]
    affinity = _affinity_lookup(known, signatures) if known else None
    pools: Dict[int, List[str]] = {}
    if signatures:
        for path, channel in items:
            if path in signatures:
                pools.setdefault(channel, []).append(path)

    triplets: List[Triplet] = []
    for i in range(0, len(items), 3):
        chunk = items[i : i + 3]
        by_channel = {ch: path for path, ch in chunk}
        paths = [path for path, _ in chunk]
        triplet = Triplet(
            red=by_channel.get(RED, paths[0] if paths else ""),
            green=by_channel.get(GREEN, paths[1] if len(paths) > 1 else ""),
            blue=by_channel.get(BLUE, paths[2] if len(paths) > 2 else ""),
            ok=len(chunk) == 3 and set(by_channel) == {RED, GREEN, BLUE},
        )
        if triplet.ok and signatures and affinity is not None:
            score = triplet_affinity(triplet, signatures)
            if score is not None and (
                score < min_affinity
                or not (_mutual_best(triplet, pools, affinity) or (seconds is not None and _tight_in_time(items, i, seconds)))
            ):
                triplet = replace(triplet, ok=False)
        triplets.append(triplet)
    return triplets


def place_triplet(probes: Dict[str, Optional[FrameProbe]], min_affinity: float = MIN_TRIPLET_AFFINITY) -> Tuple[Optional[Triplet], str]:
    """Assign three hand-picked files to red, green and blue by their dominant channel.

    Returns the triplet and "", or None and why: "channels" when the three are not one of each
    (a file that could not be probed counts as unknown), "picture" when they do not show one frame.
    """
    if len(probes) != 3 or any(pr is None for pr in probes.values()):
        return None, "channels"
    by_channel = {classify_channel(pr.means): path for path, pr in probes.items() if pr is not None}
    if set(by_channel) != {RED, GREEN, BLUE}:
        return None, "channels"
    triplet = Triplet(red=by_channel[RED], green=by_channel[GREEN], blue=by_channel[BLUE], ok=True)
    score = triplet_affinity(triplet, {path: pr.signature for path, pr in probes.items() if pr is not None})
    if score is not None and score < min_affinity:
        return None, "picture"
    return triplet, ""


def estimate_shift(ref_gray: np.ndarray, mov_gray: np.ndarray) -> Tuple[float, float]:
    """Sub-pixel translation of ``mov_gray`` relative to ``ref_gray`` (phase correlation)."""
    h, w = ref_gray.shape[:2]
    scale = 1.0
    r, m = ref_gray, mov_gray
    if w > _EST_WIDTH:
        scale = w / _EST_WIDTH
        sz = (_EST_WIDTH, max(1, round(h / scale)))
        r = negpy_core.resize_area(np.ascontiguousarray(ref_gray, dtype=np.float32), sz)
        m = negpy_core.resize_area(np.ascontiguousarray(mov_gray, dtype=np.float32), sz)
    r = np.ascontiguousarray(r, dtype=np.float32)
    m = np.ascontiguousarray(m, dtype=np.float32)
    (dx, dy), _resp = negpy_core.phase_correlate(r, m)
    return dx * scale, dy * scale


def _window_origins(first: int, last: int, size: int, most: int) -> np.ndarray:
    """Evenly spread window starts from ``first`` to ``last``, without overlap."""
    if last < first:
        return np.zeros(0, dtype=int)
    return np.linspace(first, last, min(most, 1 + (last - first) // size)).round().astype(int)


def _fit_similarity(at: np.ndarray, shift: np.ndarray, weight: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(size and turn as a 2x2 matrix, shift at the origin) of the weighted least-squares fit of shift = matrix @ at + origin."""
    total = weight.sum()
    mid, mean = weight @ at / total, weight @ shift / total
    p, q = at - mid, shift - mean
    spread = float(weight @ (p * p).sum(axis=1))
    size = float(weight @ (p * q).sum(axis=1)) / spread
    turn = float(weight @ (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])) / spread
    change = np.array([[size, -turn], [turn, size]])
    return change, mean - change @ mid


def _corner_moves(matrix: np.ndarray, w: int, h: int) -> np.ndarray:
    """How far ``matrix`` moves each corner of a ``w`` x ``h`` frame, as (x, y) rows."""
    corners = np.array([(x, y) for x in (0, w - 1) for y in (0, h - 1)], dtype=np.float64)
    return corners @ matrix[:, :2].T + matrix[:, 2] - corners


def _fit_windows(at: np.ndarray, rest: np.ndarray, w: int, h: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """`_fit_similarity` of the windows that agree with each other, which ones do, and which ones lie well apart
    from the fit. None when too few agree, or too loosely. Every window counts alike: sharp things read far clearer than grain."""
    error = np.abs(rest - np.median(rest, axis=0)).max(axis=1)
    keep = (error < 2.0).astype(np.float64)
    change, off, spread, reach = np.zeros((2, 2)), np.zeros(2), 0.0, 0.0
    for _ in range(12):
        agree = keep > 0
        if agree.sum() < max(_MIN_WINDOWS, 0.3 * len(keep)):
            return None
        # Size and turn need windows on more than one side of the frame.
        if np.ptp(at[agree, 0]) > 0.4 * w and np.ptp(at[agree, 1]) > 0.4 * h:
            change, off = _fit_similarity(at, rest, keep)
        else:
            change, off = np.zeros((2, 2)), keep @ rest / keep.sum()
        error = np.hypot(*(rest - at @ change.T - off).T)
        spread = float(np.median(error[agree]))
        # Tukey's biweight: a window this far off has no say.
        reach = min(max(4.0 * spread, 0.2), 1.5)
        keep = np.clip(1.0 - (error / reach) ** 2, 0.0, None) ** 2
    return None if spread > _MAX_SPREAD else (change, off, keep > 0, error > 2 * reach)


def estimate_registration(ref: np.ndarray, mov: np.ndarray, start: np.ndarray, floor: float) -> List[Tuple[np.ndarray, float]]:
    """The 2x3 matrix (shift, size, turn) from a pixel of ``ref`` to its place in ``mov``, with the share of
    the windows that agree. Two when a holder moves apart from the film: first the one that fills the middle of
    the view. Empty when too few windows agree. ``start`` is a matrix right to a few pixels. At full size the windows match the film's
    grain, because a scene edge also holds the fringes of the taking lens."""
    h, w = ref.shape
    linear, move = start[:, :2], start[:, 2]
    away = _corner_moves(start, w, h)
    left, top = np.ceil(np.maximum(-away.min(axis=0), 0)).astype(int)
    right, bottom = np.ceil(np.maximum(away.max(axis=0), 0)).astype(int)
    for size in (256, 128):
        ys = _window_origins(top, h - size - bottom, size, _FIT_ROWS)
        xs = _window_origins(left, w - size - right, size, _FIT_COLS)
        if min(len(ys), len(xs)) >= 3:
            break
    else:
        return []
    here = np.array([(x, y) for y in ys for x in xs])
    middle = here + (size - 1) / 2
    expected = middle @ linear.T + move - middle
    there = here + np.rint(expected).astype(int)
    found = negpy_core.window_shifts(ref, mov, size, np.hstack((here[:, ::-1], there[:, ::-1])).tolist(), floor)
    # Windows without shared grain read less: bare light, a holder out of focus, deep noise.
    clear = found[:, 2] > _MIN_STRENGTH / size
    center = np.array([(w - 1) / 2, (h - 1) / 2])
    at, rest = middle[clear] - center, (found[:, :2] - expected)[clear]
    # A holder surrounds the film, so the film's windows weigh most here.
    central = np.exp(-8 * ((at / center) ** 2).sum(axis=1))
    fits: List[Tuple[float, np.ndarray, float]] = []
    change = np.zeros((2, 2))
    while len(fits) < 2 and len(at) >= _MIN_WINDOWS:
        # One camera drew both groups, so the second starts from the size and turn of the first.
        fit = _fit_windows(at, rest - at @ change.T, w, h)
        if fit is None:
            break
        more, off, agree, apart = fit
        change = change + more
        matrix = np.column_stack((linear + change, move + off - change @ center))
        fits.append((float(central[agree].sum()), matrix, np.count_nonzero(agree) / len(here)))
        at, rest, central = at[apart], rest[apart], central[apart]
    return [(matrix, share) for _middle, matrix, share in sorted(fits, key=lambda fit: -fit[0])]


def _registration(ref: np.ndarray, mov: np.ndarray, max_shift: float, floor: float) -> Optional[np.ndarray]:
    """The matrix from ``ref`` to ``mov``: the grain's when the whole frame's shift confirms it, else that
    shift. An implausible shift proves nothing, so the grain decides alone then. None when it cannot."""
    h, w = ref.shape
    # Most scans move by a few pixels.
    fits = estimate_registration(ref, mov, np.eye(2, 3), floor)
    shift = np.array(estimate_shift(ref, mov))
    if not np.abs(shift).max() <= max_shift:  # also refuses NaN
        return fits[0][0] if fits else None
    whole = np.column_stack((np.eye(2), shift))
    middle = np.array([(w - 1) / 2, (h - 1) / 2, 1.0])

    def confirmed(fits: List[Tuple[np.ndarray, float]]) -> Optional[np.ndarray]:
        """The first fit near the whole frame's shift, measured mid-frame, where size and turn move nothing.
        A minority can be dust on the sensor, so its fit must lie near at the corners too."""
        for matrix, share in fits:
            if np.abs((matrix - whole) @ middle).max() <= _MAX_GAP * max(1.0, w / _EST_WIDTH):
                near = np.abs(_corner_moves(matrix, w, h) - _corner_moves(whole, w, h)).max() < 2.0
                return matrix if share >= _SURE_SHARE or near else None
        return None

    matrix = confirmed(fits)
    if matrix is None:
        start = whole
        if w > _EST_WIDTH:
            # A larger size or turn takes the outer windows out of reach of one shift.
            dsize = (_EST_WIDTH, max(1, round(h * _EST_WIDTH / w)))
            scale = np.array([w / dsize[0], h / dsize[1]])
            coarse = estimate_registration(
                negpy_core.resize_area(ref, dsize), negpy_core.resize_area(mov, dsize), np.column_stack((np.eye(2), shift / scale)), floor
            )
            if coarse and coarse[0][1] >= _SURE_SHARE:
                start = np.column_stack((coarse[0][0][:, :2], coarse[0][0][:, 2] * scale))
        matrix = confirmed(estimate_registration(ref, mov, start, floor))
    return whole if matrix is None else matrix


def _align_to(ref_gray: np.ndarray, mov: np.ndarray, mov_ch: int, max_shift: float) -> np.ndarray:
    """Extract ``mov_ch`` and move it so its scene content lines up with ``ref_gray``. No-op if
    neither the grain nor the whole frame gives a plausible shift."""
    plane = negpy_core.extract_channel(np.ascontiguousarray(mov, dtype=np.float32), mov_ch)
    floor = _LOG_FLOOR * (np.iinfo(mov.dtype).max if np.issubdtype(mov.dtype, np.integer) else 1.0)
    matrix = _registration(ref_gray, plane, max_shift, floor)
    if matrix is None:
        return mov[..., mov_ch]
    h, w = plane.shape[:2]
    return negpy_core.warp_affine(plane, matrix, (w, h), inverse_map=True, interpolation="cubic")


def assemble_rgb(r: np.ndarray, g: np.ndarray, b: np.ndarray, align: bool = True) -> np.ndarray:
    """Assemble one HxWx3 image: red channel from the red shot, green from green, blue from blue.

    With ``align``, red and blue are registered to the green exposure first: shift, size and turn. The
    film drifts between the shots, and the lens draws each color at its own size. Green is the
    reference because resampling softens a channel and green carries the most detail.
    """
    if not (r.shape == g.shape == b.shape):
        raise ValueError(f"RGB-scan exposures differ in shape: {r.shape}, {g.shape}, {b.shape}")
    if align:
        ref = negpy_core.extract_channel(np.ascontiguousarray(g, dtype=np.float32), GREEN)
        max_shift = max(16.0, 0.02 * r.shape[1])
        r_plane = _align_to(ref, r, RED, max_shift)
        b_plane = _align_to(ref, b, BLUE, max_shift)
        if np.float32 in (r_plane.dtype, b_plane.dtype):
            return negpy_core.stack_channels(*(np.ascontiguousarray(p, dtype=np.float32) for p in (r_plane, ref, b_plane)))
    return negpy_core.pick_channels(*(np.ascontiguousarray(x, dtype=r.dtype) for x in (r, g, b)))


def merge_rgb_triplet(
    decode_fn: Callable[[str], np.ndarray],
    red_path: str,
    green_path: str,
    blue_path: str,
    align: bool = True,
) -> np.ndarray:
    """Decode the three exposures via ``decode_fn`` and assemble them into one frame."""
    return assemble_rgb(decode_fn(red_path), decode_fn(green_path), decode_fn(blue_path), align=align)


def rgbscan_token(config: RgbScanConfig) -> str:
    """Identity of the active triplet, folded into the render source hash. Empty when inactive."""
    if not is_rgb_triplet(config):
        return ""
    return composite_token("rgb", config, (config.green_path, config.blue_path))
