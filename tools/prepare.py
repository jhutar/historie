#!/usr/bin/env python3
"""Prepare a scan: crop margins, split 2-page spreads, emit full-res crops + JSON manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from historie import imaging
from historie.logsetup import configure, get_logger


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True, help="input scan (jpg/png)")
    p.add_argument("--out-dir", required=True, help="directory for crops + manifest")
    p.add_argument("--margin", type=int, default=40, help="padding kept around content (px)")
    p.add_argument("--min-gutter", type=int, default=50, help="min gutter width for split (px)")
    p.add_argument("--no-split", action="store_true", help="never split, treat as single page")
    p.add_argument("--split-at", type=int, default=None, help="force split at this x coordinate")
    p.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                   help="manual rotation, clockwise")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--debug", action="store_true")
    return p.parse_args(argv)


def prepare(img, *, margin: int, min_gutter: int, no_split: bool,
            split_at: int | None) -> list[tuple[str, tuple[int, int, int, int], "object"]]:
    """Run the detection pipeline on a BGR image.

    Returns list of (page_id, bbox_in_original, cropped_image).
    bbox is (x, y, w, h) in original (pre-deskew) coordinates — deskew
    rotation is around center so bboxes stay approximately valid.
    """
    log = get_logger("prepare")
    if not no_split and split_at is not None:
        halves = imaging.split_spread(img, split_at=split_at)
        log.info("forced split at x=%d -> %d halves", split_at, len(halves))
    else:
        gutter = None if no_split else imaging.find_gutter(img, min_gutter)
        if gutter is not None:
            log.info("gutter found at x=%d (min_gutter=%d) -> splitting", gutter, min_gutter)
            halves = imaging.split_spread(img, min_gutter=min_gutter)
        else:
            log.info("no gutter (min_gutter=%d) -> single page", min_gutter)
            halves = [img]

    regions = []
    x_offset = 0
    for i, half in enumerate(halves, start=1):
        crop = imaging.crop_margins(half, padding=margin)
        cx, cy, cw, ch = imaging.content_bbox(half)
        bbox = (x_offset + max(0, cx - margin), max(0, cy - margin),
                min(half.shape[1], cw + 2 * margin), min(half.shape[0], ch + 2 * margin))
        log.info("page p%d: half %dx%d, content bbox %s, crop %dx%d",
                 i, half.shape[1], half.shape[0], bbox, crop.shape[1], crop.shape[0])
        regions.append((f"p{i}", bbox, crop))
        x_offset += half.shape[1]
    return regions


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    configure("prepare", verbose=args.verbose, debug=args.debug)
    log = get_logger("prepare")

    src = Path(args.image)
    if not src.exists():
        log.error("image not found: %s", src)
        return 1
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = imaging.load(str(src))
    log.info("loaded %s: %dx%d", src.name, img.shape[1], img.shape[0])
    if args.rotate:
        img = imaging.rotate(img, args.rotate)
        log.info("rotated %d deg -> %dx%d", args.rotate, img.shape[1], img.shape[0])
    px, py, pw, ph = imaging.page_bbox(img)
    if (px, py, pw, ph) != (0, 0, img.shape[1], img.shape[0]):
        log.info("page area %s, cropping dark frame", (px, py, pw, ph))
        img = img[py:py + ph, px:px + pw]
    img, angle = imaging.deskew(img)
    if angle:
        log.info("deskewed by %.2f deg", angle)

    regions = prepare(img, margin=args.margin, min_gutter=args.min_gutter,
                      no_split=args.no_split, split_at=args.split_at)

    stem = src.stem
    manifest = {
        "source": src.name,
        "width": img.shape[1],
        "height": img.shape[0],
        "deskew_angle": round(angle, 3),
        "regions": [],
    }
    for page_id, bbox, crop in regions:
        out_name = f"{stem}_{page_id}.jpg"
        out_path = out_dir / out_name
        with open(out_path, "wb") as f:
            f.write(imaging.to_jpeg_bytes(crop))
        log.info("wrote %s (%dx%d)", out_path, crop.shape[1], crop.shape[0])
        manifest["regions"].append({"id": page_id, "bbox": list(bbox), "output": out_name})

    manifest_path = out_dir / f"{stem}_regions.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    log.info("wrote %s (%d regions)", manifest_path, len(manifest["regions"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
