"""OpenCV image preprocessing for historical document scans.

All functions operate on numpy arrays (BGR or grayscale uint8) and are
pure/local — no network, no ML models.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

#: Qwen default max input pixels (image is downscaled to fit this).
QWEN_MAX_PIXELS = 1_003_520
#: Gemini tile size in pixels; each tile costs 258 tokens.
GEMINI_TILE = 768
GEMINI_TILE_TOKENS = 258


def _exif_orientation(data: bytes) -> int:
    """Parse EXIF orientation tag (1-8) from JPEG bytes; 1 if absent."""
    if data[:2] != b"\xff\xd8":
        return 1
    i = 2
    n = len(data)
    while i + 4 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker == 0xD8 or marker == 0x01 or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if i + 4 >= n:
            break
        seg_len = int.from_bytes(data[i + 2 : i + 4], "big")
        if marker == 0xE1 and data[i + 4 : i + 10] == b"Exif\x00\x00":
            return _exif_orientation_from_tiff(data[i + 10 : i + 2 + seg_len])
        i += 2 + seg_len
    return 1


def _exif_orientation_from_tiff(tiff: bytes) -> int:
    """Read orientation (tag 0x0112) from a TIFF header block."""
    if len(tiff) < 8:
        return 1
    endian = "<" if tiff[:2] == b"II" else ">"
    ifd_offset = int.from_bytes(tiff[4:8], endian)
    if ifd_offset + 2 > len(tiff):
        return 1
    n_entries = int.from_bytes(tiff[ifd_offset : ifd_offset + 2], endian)
    for k in range(n_entries):
        entry = tiff[ifd_offset + 2 + k * 12 : ifd_offset + 2 + (k + 1) * 12]
        if len(entry) < 12:
            break
        tag = int.from_bytes(entry[0:2], endian)
        if tag == 0x0112:
            return int.from_bytes(entry[8:10], endian)
    return 1


def load(path: str) -> np.ndarray:
    """Load image, applying EXIF orientation. Returns BGR uint8 array."""
    data = Path(path).read_bytes()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode image: {path}")
    orientation = _exif_orientation(data)
    if orientation == 3:
        img = cv2.rotate(img, cv2.ROTATE_180)
    elif orientation == 6:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif orientation == 8:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def rotate(img: np.ndarray, deg: int) -> np.ndarray:
    """Rotate image 90/180/270 degrees clockwise; 0 returns input."""
    if deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _ink_mask(img: np.ndarray) -> np.ndarray:
    """Binarize so ink=255, paper=0 (Otsu)."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def deskew(img: np.ndarray, max_angle: float = 5.0) -> tuple[np.ndarray, float]:
    """Estimate skew via min-area rect on ink; rotate if |angle| <= max_angle.

    Returns (rotated_img, applied_angle).
    """
    binary = _ink_mask(img)
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 50:
        return img, 0.0
    angle = cv2.minAreaRect(coords)[-1]
    # minAreaRect angle in (-90, 0]; normalize to (-45, 45]
    if angle < -45:
        angle += 90
    if abs(angle) > max_angle:
        return img, 0.0
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    return rotated, angle


def enhance(img: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Grayscale + CLAHE contrast enhancement."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(gray)


def page_bbox(img: np.ndarray, dark_thresh: int = 128, frac: float = 0.5) -> tuple[int, int, int, int]:
    """Bounding box (x, y, w, h) of the paper area, excluding dark scanner frame.

    A column/row belongs to the frame if > frac of its pixels are darker
    than dark_thresh. Falls back to full image if no page found.
    """
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = (gray < dark_thresh).astype(np.float32)
    h, w = gray.shape

    def extent(proj: np.ndarray) -> tuple[int, int]:
        idx = np.nonzero(proj <= frac)[0]
        if len(idx) == 0:
            return 0, len(proj) - 1
        return int(idx[0]), int(idx[-1])

    col_frac = dark.sum(axis=0) / h
    row_frac = dark.sum(axis=1) / w
    x0, x1 = extent(col_frac)
    y0, y1 = extent(row_frac)
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def crop_dark_frame(img: np.ndarray, dark_thresh: int = 128,
                    frac: float = 0.5,
                    gutter_cut: tuple[int | None, int | None] | None = None,
                    ) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Crop the dark scanner frame off; returns (cropped_img, bbox) or (img, None).

    bbox is (x, y, w, h) of the kept page area; None if no frame was found.
    ``gutter_cut`` = (left_cut, right_cut) from find_page_gutter: absolute x
    where the binding-gutter shadow ends per side; x-bounds tighten to it when
    it sits deeper inside than the detected frame edge.
    """
    x, y, w, h = page_bbox(img, dark_thresh, frac)
    if gutter_cut is not None:
        left, right = gutter_cut
        if left is not None and left > x:
            w -= left - x
            x = left
        if right is not None and right < x + w:
            w = max(0, right - x)
    if (x, y, w, h) == (0, 0, img.shape[1], img.shape[0]):
        return img, None
    return img[y:y + h, x:x + w], (x, y, w, h)


def paper_bbox(img: np.ndarray, thr: int = 160, frac: float = 0.40,
               min_cover: float = 0.30) -> tuple[int, int, int, int] | None:
    """Bounding box (x, y, w, h) of the bright paper/page region, or None.

    Photos of books show a dark brightness ramp running from the table
    into the photo edge; the paper itself is the bright plateau. A
    column/row belongs to paper when \u2265 frac of its pixels are brighter
    than thr. Returns None when no distinct paper region exists (paper
    covers the whole image, blank pages) so callers fall back to ink.
    """
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    bright = (gray > thr).astype(np.float32)
    col = bright.mean(axis=0)
    row = bright.mean(axis=1)
    cix = np.nonzero(col > frac)[0]
    rix = np.nonzero(row > frac)[0]
    if cix.size == 0 or rix.size == 0:
        return None
    x0, x1 = int(cix[0]), int(cix[-1])
    y0, y1 = int(rix[0]), int(rix[-1])
    if (x0, y0, x1 - x0 + 1, y1 - y0 + 1) == (0, 0, w, h):
        return None  # whole image is paper: nothing to trim
    if (x1 - x0 + 1) * (y1 - y0 + 1) < min_cover * w * h:
        return None  # too small to be a page
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def _ink_bbox(img: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box (x, y, w, h) of ink content via row/col projections."""
    binary = _ink_mask(img)
    col_proj = binary.sum(axis=0) / 255
    row_proj = binary.sum(axis=1) / 255
    h, w = img.shape[:2]
    if col_proj.max() == 0 or row_proj.max() == 0:
        return 0, 0, w, h

    def _extent(proj: np.ndarray) -> tuple[int, int]:
        thresh = max(1.0, 0.01 * proj.max())
        idx = np.nonzero(proj > thresh)[0]
        return int(idx[0]), int(idx[-1])

    x0, x1 = _extent(col_proj)
    y0, y1 = _extent(row_proj)
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def content_bbox(img: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box (x, y, w, h) of the page content.

    Paper region for photos of books (bright pages on a darker table),
    falling back to the ink bounding box for scans where the paper covers
    the whole image.
    """
    return paper_bbox(img) or _ink_bbox(img)


def crop_margins_bbox(img: np.ndarray,
                      padding: int = 40) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop to content; returns (cropped_img, bbox_in_img).

    Paper-based crops keep only a small pad (the paper edge is the natural
    margin) so dark photo-edge ramps stay out; ink-based crops keep
    ``padding`` around the text.
    """
    pb = paper_bbox(img)
    if pb is not None:
        x, y, w, h = pb
        pad = min(8, padding)
    else:
        x, y, w, h = _ink_bbox(img)
        pad = padding
    H, W = img.shape[:2]
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(W, x + w + pad)
    y1 = min(H, y + h + pad)
    return img[y0:y1, x0:x1], (x0, y0, x1 - x0, y1 - y0)


def crop_margins(img: np.ndarray, padding: int = 40) -> np.ndarray:
    """Crop to content with padding; returns full image if empty."""
    crop, _ = crop_margins_bbox(img, padding)
    return crop


def _column_ink_profile(img: np.ndarray) -> np.ndarray:
    """Smoothed per-column ink projection over the Otsu ink mask.

    Shared primitive for gutter detection: spreads (find_gutter) and single
    pages (find_page_gutter) both analyze this profile. Values are ink pixel
    counts (0..img height); callers normalize as needed.
    """
    binary = _ink_mask(img)
    return cv2.GaussianBlur(binary.sum(axis=0).astype(np.float32),
                            (1, 15), 5).reshape(-1) / 255


def _gutter_flank(col: np.ndarray, lo: int, hi: int, sub_lo: int, sub_hi: int) -> float | None:
    """Median of the smoothed profile over a flanking stretch, or None if empty.

    Used to verify text exists outside a gutter candidate: the whole band
    stretch before the left run (lo:sub_lo) and after the right run
    (sub_hi:hi) must be inked, proving the runs are pages, not image edges.
    """
    seg = col[max(lo, sub_lo):min(hi, sub_hi)]
    if seg.size == 0:
        return None
    return float(np.median(seg))


def find_gutter(img: np.ndarray, min_gutter: int = 50,
                low_frac: float = 0.10, ridge_ratio: float = 2.0) -> int | None:
    """Find the sewn fold (dark vertical line) between two spread pages.

    Landscape spreads only (w > h); returns None for portraits.

    Model of a spread in the column ink profile: a dark ridge (the paper
    fold / stitching line) rising between two wide low-ink runs (the blank
    gutter), with text plateaus outside both runs. Steps:
    1. smoothed column ink profile over the central band (25-75% width);
    2. low-ink runs (below low_frac * median column ink, minimum len);
    3. for each pair of consecutive runs both >= min_gutter wide, the flank
       outside must still be inked (edges are not pages);
    4. the fold = strongest column (ridge) in the gap between the runs,
       provided it is ridge_ratio denser than the runs and near the center.

    Returns the fold x coordinate, or None (caller falls back to middle).
    """
    h, w = img.shape[:2]
    if w <= h:
        return None
    col = _column_ink_profile(img)
    positive = col[col > 0]
    med = float(np.median(positive)) if positive.size else 0.0
    thr = max(2.0, low_frac * med)
    lo, hi = int(0.25 * w), int(0.75 * w)

    runs: list[tuple[int, int]] = []
    start = 0
    in_run = False
    for x in range(lo, hi):
        low = col[x] < thr
        if low and not in_run:
            start, in_run = x, True
        elif not low and in_run:
            runs.append((start, x - 1))
            in_run = False
    if in_run:
        runs.append((start, hi - 1))
    # micro-runs inside the fold (lighter columns of a textured seam) would
    # split the real gap; keep only runs >= min_gutter//4 wide
    runs = [r for r in runs if r[1] - r[0] + 1 >= min_gutter // 4]

    for (a1, b1), (a2, b2) in zip(runs, runs[1:]):
        # each blank run must be wide enough; halves of min_gutter so an
        # off-center fold still leaves two qualifying runs
        if b1 - a1 + 1 < min_gutter // 2 or b2 - a2 + 1 < min_gutter // 2:
            continue
        left_flank = _gutter_flank(col, lo, hi, lo, a1)
        right_flank = _gutter_flank(col, lo, hi, b2 + 1, hi)
        if left_flank is None or right_flank is None:
            continue
        if left_flank < thr or right_flank < thr:
            continue
        g0, g1 = b1 + 1, a2 - 1
        if g1 - g0 + 1 < min_gutter // 4:
            continue
        seg = col[g0:g1 + 1]
        m = float(seg.max())
        plateau = np.nonzero(seg >= 0.999 * m)[0]
        ridge = g0 + int(round(float(plateau.mean())))
        run_ink = max(np.median(col[a1:b1 + 1]), np.median(col[a2:b2 + 1]), 2.0)
        if col[ridge] > ridge_ratio * run_ink and 0.35 * w <= ridge <= 0.65 * w:
            return ridge
    return None


def find_page_gutter(img: np.ndarray, min_gutter: int = 50,
                     ink_thr: float = 0.5) -> tuple[int | None, int | None]:
    """Find the binding gutter (dark fold shadow) at either edge of a single page.

    Single pages scanned from a bound book show a dark ramp where the paper
    curves into the binding: an edge-anchored run of columns with ink fraction
    at/above ``ink_thr``. Returns (left_cut, right_cut): the absolute x where
    paper begins on each side, or None when no qualifying band exists there.
    A band must be at least min_gutter px wide and must end at real paper
    (never covers the whole image). Text cannot be cut: handwriting columns
    stay far below ink_thr.
    """
    col = _column_ink_profile(img) / img.shape[0]
    w = col.size
    left = right = None
    end = 0
    while end < w and col[end] >= ink_thr:
        end += 1
    if end >= min_gutter and end < w:
        left = end
    start = w - 1
    while start >= 0 and col[start] >= ink_thr:
        start -= 1
    if w - 1 - start >= min_gutter and start >= 0:
        right = start + 1
    return left, right


def split_spread(img: np.ndarray, min_gutter: int = 50,
                 split_at: int | None = None) -> list[np.ndarray]:
    """Split a scan into pages: [left, right], or [img] for a single page.

    Landscape images (w > h) are spreads and always split: at the sewn fold
    when find_gutter() detects one, otherwise at the middle. Portraits are
    single pages and returned untouched. split_at forces a coordinate.
    """
    if split_at is not None:
        return [img[:, :split_at], img[:, split_at:]]
    h, w = img.shape[:2]
    if w <= h:
        return [img]
    x = find_gutter(img, min_gutter)
    if x is None:
        x = w // 2
    return [img[:, :x], img[:, x:]]


def tile_vertical(img: np.ndarray, n: int = 1, overlap: float = 0.10) -> list[np.ndarray]:
    """Split image into n horizontal strips with relative overlap.

    n=1 returns [img]. Overlap is fraction of strip height.
    """
    if n <= 1:
        return [img]
    h = img.shape[0]
    strip_h = math.ceil(h / n * (1 + overlap))
    step = (h - strip_h) / (n - 1)
    strips = []
    for i in range(n):
        y0 = round(i * step)
        y1 = h if i == n - 1 else min(h, y0 + strip_h)
        strips.append(img[y0:y1, :])
    return strips


def resize_cap(img: np.ndarray, max_side: int | None) -> np.ndarray:
    """Downscale so longest side <= max_side; unchanged if already smaller."""
    if max_side is None:
        return img
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / longest
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def cap_pixels(img: np.ndarray, max_pixels: int) -> np.ndarray:
    """Downscale so h*w <= max_pixels; unchanged (same object) if already under."""
    h, w = img.shape[:2]
    if h * w <= max_pixels:
        return img
    scale = math.sqrt(max_pixels / (h * w))
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def estimate_tokens(img: np.ndarray, provider: str) -> int:
    """Estimate vision input tokens for an image under a provider's scheme.

    provider: 'qwen' (dynamic res, max_pixels cap) or 'gemini' (768px tiles).
    """
    h, w = img.shape[:2]
    if provider == "qwen":
        pixels = h * w
        if pixels > QWEN_MAX_PIXELS:
            scale = math.sqrt(QWEN_MAX_PIXELS / pixels)
            h, w = int(h * scale), int(w * scale)
        return math.ceil(h / 28) * math.ceil(w / 28) // 4 + 2
    if provider == "gemini":
        return math.ceil(w / GEMINI_TILE) * math.ceil(h / GEMINI_TILE) * GEMINI_TILE_TOKENS
    raise ValueError(f"unknown provider for token estimation: {provider}")


def to_jpeg_bytes(img: np.ndarray, quality: int = 90) -> bytes:
    """Encode image as JPEG bytes."""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()
