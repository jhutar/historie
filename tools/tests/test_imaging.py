"""Unit tests for historie.imaging on synthetic images."""

import numpy as np
import pytest

from historie import imaging


def make_page(w=400, h=300, ink_box=(50, 40, 300, 220)) -> np.ndarray:
    """White page with a black rectangle as 'text'."""
    img = np.full((h, w, 3), 255, np.uint8)
    x, y, bw, bh = ink_box
    img[y:y + bh, x:x + bw] = 0
    return img


def test_content_bbox():
    img = make_page()
    x, y, w, h = imaging.content_bbox(img)
    assert (x, y, w, h) == (50, 40, 300, 220)


def test_content_bbox_blank_page_returns_full():
    img = np.full((100, 200, 3), 255, np.uint8)
    assert imaging.content_bbox(img) == (0, 0, 200, 100)


def make_photo_page(w=600, h=400, page=(60, 40, 480, 320)) -> np.ndarray:
    """Bright page on a dark photo edge (table ramp), like a book photo."""
    img = np.full((h, w, 3), 110, np.uint8)   # dark table
    x, y, pw, ph = page
    img[y:y + ph, x:x + pw] = 170             # bright-ish paper
    img[y + 20:y + ph - 20, x + 20:x + pw - 20] = 120  # handwritten text zone
    return img


def test_paper_bbox_on_photo():
    img = make_photo_page()
    assert imaging.paper_bbox(img) == (60, 40, 480, 320)


def test_paper_bbox_full_paper_is_none():
    img = np.full((200, 300, 3), 200, np.uint8)
    assert imaging.paper_bbox(img) is None


def test_content_bbox_prefers_paper():
    # photo: paper region wins over ink (text zone is inside paper anyway)
    img = make_photo_page()
    x, y, w, h = imaging.content_bbox(img)
    assert (x, y, w, h) == (60, 40, 480, 320)


def test_crop_margins_photo_strips_dark_edge():
    img = make_photo_page(page=(60, 40, 480, 320))
    crop, box = imaging.crop_margins_bbox(img, padding=40)
    # paper pad is capped at 8: dark 60px table strip on the left stays out
    assert box[0] == 52
    assert box[1] == 32
    assert crop.shape == (336, 496, 3)


def test_crop_margins():
    img = make_page()
    crop = imaging.crop_margins(img, padding=10)
    assert crop.shape == (240, 320, 3)  # (220+20) x (300+20)


def test_find_gutter_two_page():
    # two text blocks with a clear central gutter, no fold line
    img = np.full((300, 800, 3), 255, np.uint8)
    img[40:260, 50:330] = 0    # left page text
    img[40:260, 470:750] = 0   # right page text
    # clean gutter has no ridge -> None; split falls back to middle
    assert imaging.find_gutter(img, min_gutter=50) is None


def test_find_gutter_seam():
    # two pages + dark fold line (sewn paper) inside the gutter, off-center
    img = np.full((300, 800, 3), 255, np.uint8)
    img[40:260, 50:310] = 0    # left page text
    img[40:260, 490:750] = 0   # right page text
    img[40:260, 350:365] = 0   # fold line
    x = imaging.find_gutter(img, min_gutter=50)
    assert x is not None
    assert 345 <= x <= 370


def test_find_gutter_portrait():
    # portrait (single page) never reports a gutter, even with a seam
    img = np.full((800, 300, 3), 255, np.uint8)
    img[40:300, 120:180] = 0
    img[300:760, 140:160] = 0
    assert imaging.find_gutter(img, min_gutter=50) is None


def test_find_gutter_single_page_none():
    # landscape but text spans the full width: only image-edge "runs" exist,
    # no flanking text -> no fold
    img = make_page(w=800, h=300, ink_box=(50, 40, 700, 220))
    assert imaging.find_gutter(img, min_gutter=50) is None


def test_find_gutter_landscape_dense_edges():
    # full-bleed text edge-to-edge: nothing to detect, no false fold
    img = np.full((300, 800, 3), 255, np.uint8)
    img[:, :] = 128
    img[20:280, 0:800] = 0
    assert imaging.find_gutter(img, min_gutter=50) is None


def test_find_page_gutter_left():
    # single page: dark binding ramp on the left, text after a paper margin
    img = np.full((400, 800, 3), 255, np.uint8)
    img[:, 0:200] = 0            # binding shadow (dark ramp)
    img[40:360, 450:750] = 0     # text block
    left, right = imaging.find_page_gutter(img, min_gutter=50)
    assert left is not None and 180 <= left <= 220
    assert right is None


def test_find_page_gutter_right():
    img = np.full((400, 800, 3), 255, np.uint8)
    img[40:360, 50:350] = 0      # text block
    img[:, 600:800] = 0          # binding shadow on the right
    left, right = imaging.find_page_gutter(img, min_gutter=50)
    assert left is None
    assert right is not None and 580 <= right <= 620


def test_find_page_gutter_none():
    # text spans most of the width, edges clean: no band
    img = make_page(w=800, h=400, ink_box=(50, 40, 700, 320))
    assert imaging.find_page_gutter(img, min_gutter=50) == (None, None)


def test_find_page_gutter_too_narrow():
    img = np.full((400, 800, 3), 255, np.uint8)
    img[:, 0:30] = 0             # band below min_gutter
    img[40:360, 100:750] = 0
    assert imaging.find_page_gutter(img, min_gutter=50) == (None, None)


def test_find_page_gutter_all_dark():
    img = np.full((400, 800, 3), 0, np.uint8)
    assert imaging.find_page_gutter(img, min_gutter=50) == (None, None)


def test_crop_dark_frame_gutter_cut():
    # dark frame wider than the detected band: gutter cut tightens x-bounds
    img = np.full((400, 800, 3), 255, np.uint8)
    img[:, 0:300] = 0
    img[:, 701:800] = 0
    crop, bbox = imaging.crop_dark_frame(img, gutter_cut=(350, 600))
    x, y, w, h = bbox
    assert (x, y, w, h) == (350, 0, 250, 400)
    assert crop.shape[1] == 250


def test_crop_dark_frame_gutter_noop_when_shallower():
    # gutter cut outside the frame edge: nothing changes
    img = np.full((400, 800, 3), 255, np.uint8)
    img[:, 0:300] = 0
    img[:, 701:800] = 0
    _crop, bbox = imaging.crop_dark_frame(img, gutter_cut=(150, 760))
    assert bbox == (300, 0, 401, 400)


def test_split_spread():
    img = np.full((300, 800, 3), 255, np.uint8)
    img[40:260, 50:330] = 0
    img[40:260, 470:750] = 0
    halves = imaging.split_spread(img, min_gutter=50)
    assert len(halves) == 2
    assert halves[0].shape[1] + halves[1].shape[1] == 800


def test_split_spread_portrait():
    img = np.full((800, 300, 3), 255, np.uint8)
    img[40:760, 50:240] = 0
    assert imaging.split_spread(img, min_gutter=50) == [img]


def test_split_spread_seam_position():
    # split lands on the fold line, not the geometric middle (=400)
    img = np.full((300, 800, 3), 255, np.uint8)
    img[40:260, 50:310] = 0
    img[40:260, 490:750] = 0
    img[40:260, 350:365] = 0
    halves = imaging.split_spread(img, min_gutter=50)
    assert len(halves) == 2
    assert 345 <= halves[0].shape[1] <= 370  # seam column, not 400



def test_split_spread_forced():
    img = make_page(w=800)
    halves = imaging.split_spread(img, split_at=400)
    assert len(halves) == 2
    assert all(h.shape[1] == 400 for h in halves)


def test_tile_vertical_single():
    img = make_page()
    assert imaging.tile_vertical(img, 1) == [img]


def test_tile_vertical_covers_page():
    img = make_page(h=300)
    strips = imaging.tile_vertical(img, 3, overlap=0.10)
    assert len(strips) == 3
    strip_h = strips[0].shape[0]
    assert 110 <= strip_h <= 111  # ceil(300/3 * 1.10), float tolerance
    step = (300 - strip_h) / (len(strips) - 1)
    assert strip_h - step > 0  # consecutive strips overlap
    assert 2 * step + strip_h == 300  # last strip ends at bottom


def test_resize_cap():
    img = make_page(w=1000, h=500)
    small = imaging.resize_cap(img, 500)
    assert max(small.shape[:2]) == 500
    assert imaging.resize_cap(img, None) is img
    assert imaging.resize_cap(img, 2000) is img


def test_cap_pixels():
    img = make_page(w=4056, h=3117)  # 12.6 MP, over Qwen max_pixels
    capped = imaging.cap_pixels(img, imaging.QWEN_MAX_PIXELS)
    assert capped.shape[0] * capped.shape[1] <= imaging.QWEN_MAX_PIXELS
    # aspect ratio preserved
    assert abs(capped.shape[1] / capped.shape[0] - 4056 / 3117) < 0.02
    # under cap -> same object
    small = np.zeros((100, 100), np.uint8)
    assert imaging.cap_pixels(small, imaging.QWEN_MAX_PIXELS) is small


def test_estimate_tokens_qwen_small():
    # 1000x1000 < max_pixels cap -> ceil(1000/28)=36 -> 36*36//4 + 2 = 326
    img = np.zeros((1000, 1000), np.uint8)
    assert imaging.estimate_tokens(img, "qwen") == 36 * 36 // 4 + 2


def test_estimate_tokens_qwen_capped():
    # 4266x3243 downscaled to <= 1_003_520 px
    img = np.zeros((3243, 4266), np.uint8)
    tokens = imaging.estimate_tokens(img, "qwen")
    assert tokens < 1024  # capped image ~1148x873 -> ~340 tokens


def test_estimate_tokens_gemini():
    img = np.zeros((3243, 4266), np.uint8)
    assert imaging.estimate_tokens(img, "gemini") == 6 * 5 * 258


def test_estimate_tokens_unknown_provider():
    with pytest.raises(ValueError):
        imaging.estimate_tokens(np.zeros((10, 10), np.uint8), "nope")


def test_to_jpeg_bytes_roundtrip():
    img = make_page()
    data = imaging.to_jpeg_bytes(img)
    assert data[:2] == b"\xff\xd8"
    back = cv2_decode(data)
    assert back.shape == img.shape


def cv2_decode(data: bytes):
    import cv2
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def test_rotate():
    img = make_page(w=400, h=200)
    r90 = imaging.rotate(img, 90)
    assert r90.shape[:2] == (400, 200)
    assert imaging.rotate(img, 0) is img


def test_exif_orientation_plain_jpeg():
    img = make_page()
    assert imaging._exif_orientation(imaging.to_jpeg_bytes(img)) == 1


def test_page_bbox_with_dark_frame():
    # white page with black frame: 60px left/top, 100px right/bottom
    img = np.full((320, 420, 3), 255, np.uint8)
    img[:, :60] = 0
    img[:, -100:] = 0
    img[:60, :] = 0
    img[-100:, :] = 0
    x, y, w, h = imaging.page_bbox(img)
    assert (x, y, w, h) == (60, 60, 260, 160)


def test_page_bbox_no_frame():
    img = np.full((200, 300, 3), 255, np.uint8)
    img[50:150, 50:250] = 0  # some text
    _, _, w, h = imaging.page_bbox(img)
    assert (w, h) == (300, 200)
