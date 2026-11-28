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
                    frac: float = 0.5) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Crop the dark scanner frame off; returns (cropped_img, bbox) or (img, None).

    bbox is (x, y, w, h) of the kept page area; None if no frame was found.
    """
    x, y, w, h = page_bbox(img, dark_thresh, frac)
    if (x, y, w, h) == (0, 0, img.shape[1], img.shape[0]):
        return img, None
    return img[y:y + h, x:x + w], (x, y, w, h)


def content_bbox(img: np.ndarray) -> tuple[int, int, int, int]:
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


def crop_margins(img: np.ndarray, padding: int = 40) -> np.ndarray:
    """Crop to ink bounding box with padding; returns full image if empty."""
    x, y, w, h = content_bbox(img)
    H, W = img.shape[:2]
    x0 = max(0, x - padding)
    y0 = max(0, y - padding)
    x1 = min(W, x + w + padding)
    y1 = min(H, y + h + padding)
    return img[y0:y1, x0:x1]


def find_gutter(img: np.ndarray, min_gutter: int = 50) -> int | None:
    """Find 2-page gutter x coordinate, or None.

    Looks for the widest low-ink vertical run inside the central band
    (40-60% of width); the run center must land in 45-55% of width.
    """
    binary = _ink_mask(img)
    _, w = img.shape[:2]
    band = binary[:, int(0.40 * w) : int(0.60 * w)]
    col_ink = band.sum(axis=0) / 255
    median_ink = np.median(col_ink[col_ink > 0]) if (col_ink > 0).any() else 0.0
    low = col_ink < max(2.0, 0.02 * median_ink)
    # longest run of `low`
    best_len, best_start = 0, 0
    cur_len = 0
    for i, is_low in enumerate(low):
        cur_len = cur_len + 1 if is_low else 0
        if cur_len > best_len:
            best_len, best_start = cur_len, i - cur_len + 1
    if best_len < min_gutter:
        return None
    center = int(0.40 * w) + best_start + best_len // 2
    if not (0.45 * w <= center <= 0.55 * w):
        return None
    return center


def split_spread(img: np.ndarray, min_gutter: int = 50,
                 split_at: int | None = None) -> list[np.ndarray]:
    """Split a 2-page scan into [left, right]; [img] if no gutter.

    split_at forces a manual split coordinate.
    """
    x = split_at if split_at is not None else find_gutter(img, min_gutter)
    if x is None:
        return [img]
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
