"""Unit tests for prepare.py pipeline (synthetic scans, no API)."""

import json

import numpy as np

import prepare
from historie import imaging


def make_two_page(w=800, h=300) -> np.ndarray:
    """Synthetic 2-page spread: two text blocks, clear central gutter."""
    img = np.full((h, w, 3), 255, np.uint8)
    img[40:260, 50:330] = 0
    img[40:260, 470:750] = 0
    return img


def test_prepare_splits_two_page():
    regions = prepare.prepare(make_two_page(), margin=10, min_gutter=50,
                              no_split=False, split_at=None)
    assert len(regions) == 2
    ids = [r[0] for r in regions]
    assert ids == ["p1", "p2"]
    for _, bbox, crop in regions:
        assert len(bbox) == 4
        assert crop.size > 0


def test_prepare_no_split_flag():
    regions = prepare.prepare(make_two_page(), margin=10, min_gutter=50,
                              no_split=True, split_at=None)
    assert len(regions) == 1
    assert regions[0][0] == "p1"


def test_prepare_portrait_single_page():
    img = np.full((800, 300, 3), 255, np.uint8)
    img[40:760, 50:240] = 0
    regions = prepare.prepare(img, margin=10, min_gutter=50,
                              no_split=False, split_at=None)
    assert len(regions) == 1
    assert regions[0][0] == "p1"


def test_prepare_forced_split():
    regions = prepare.prepare(make_two_page(), margin=10, min_gutter=50,
                              no_split=False, split_at=400)
    assert len(regions) == 2


def test_main_end_to_end(tmp_path):
    img = make_two_page()
    src = tmp_path / "scan.jpg"
    imaging.to_jpeg_bytes(img)  # sanity
    import cv2
    cv2.imwrite(str(src), img)

    out_dir = tmp_path / "out"
    rc = prepare.main(["--image", str(src), "--out-dir", str(out_dir)])
    assert rc == 0

    manifest = json.loads((out_dir / "scan_regions.json").read_text())
    assert manifest["source"] == "scan.jpg"
    assert manifest["width"] == 800
    assert len(manifest["regions"]) == 2
    for region in manifest["regions"]:
        out_file = out_dir / region["output"]
        assert out_file.exists()
        assert region["bbox"][0] >= 0
        # p1 bbox on left half, p2 on right half
    assert manifest["regions"][0]["bbox"][0] < 400
    assert manifest["regions"][1]["bbox"][0] >= 400


def test_main_gutter_trim(tmp_path):
    # single portrait page: brightness-ramp binding shadow on the left
    # (like a real fold curvature), then clean paper, then text lines
    img = np.full((800, 500, 3), 255, np.uint8)
    for x in range(200):
        img[:, x] = int(40 + x / 200 * 200)  # dark ramp fading to paper
    for y in range(100, 700, 40):
        img[y:y + 8, 320:480] = 0
    src = tmp_path / "gut.jpg"
    import cv2
    cv2.imwrite(str(src), img)

    def run(extra):
        out = tmp_path / ("out" + (extra or "_x"))
        rc = prepare.main(["--image", str(src), "--out-dir", str(out)] + (extra.split() if extra else []))
        assert rc == 0
        manifest = json.loads((out / "gut_regions.json").read_text())
        assert len(manifest["regions"]) == 1
        bbox = manifest["regions"][0]["bbox"]
        crop = cv2.imread(str(out / manifest["regions"][0]["output"]))
        return crop.shape[1], bbox[0]

    w_trim, x_trim = run("")
    w_keep, x_keep = run("--no-trim-gutter")
    assert w_trim < w_keep  # gutter cut removed the ramp tail
    assert x_trim > x_keep  # page content now starts at real paper


def test_main_missing_image(tmp_path):
    assert prepare.main(["--image", str(tmp_path / "nope.jpg"),
                         "--out-dir", str(tmp_path / "out")]) == 1
