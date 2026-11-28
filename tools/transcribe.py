#!/usr/bin/env python3
"""Transcribe a scanned historical document page to Markdown (original language, verbatim)."""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import re
import sys
from pathlib import Path

from historie import imaging, prompts
from historie.logsetup import configure, get_logger
from historie.providers import PROVIDERS, ProviderError, get_provider


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True, help="page image (jpg/png)")
    p.add_argument("--out", required=True, help="output transcript .md path")
    p.add_argument("--provider", choices=sorted(PROVIDERS), default="airouter")
    p.add_argument("--model", required=True, help="model id, e.g. Qwen3.8 or gemini-2.5-pro")
    p.add_argument("--lang", choices=["de", "la", "cs"], default=None,
                   help="force language, skip detection")
    p.add_argument("--tiles", type=int, default=1, help="horizontal strips (1 = whole page)")
    p.add_argument("--tile-overlap", type=float, default=0.10, help="strip overlap fraction")
    p.add_argument("--max-side", type=int, default=None, help="downscale cap, longest side px")
    p.add_argument("--media-resolution", type=int, default=None,
                   help="Gemini only: max tokens per image")
    p.add_argument("--self-correct", action="store_true",
                   help="second pass: fix transcript against the image")
    p.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0)
    p.add_argument("--glossary", default=None, help="path to glossary.json")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--debug", action="store_true")
    return p.parse_args(argv)


def load_glossary(path: str | None) -> list[dict]:
    """Load glossary entries; empty list if path None or missing."""
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def preprocess(img, args) -> list:
    """Crop dark frame, rotate, deskew, enhance, resize-cap, tile. Returns strips."""
    log = get_logger("transcribe")
    px, py, pw, ph = imaging.page_bbox(img)
    if (px, py, pw, ph) != (0, 0, img.shape[1], img.shape[0]):
        log.info("page area %s, cropping dark frame", (px, py, pw, ph))
        img = img[py:py + ph, px:px + pw]
    if args.rotate:
        img = imaging.rotate(img, args.rotate)
    img, angle = imaging.deskew(img)
    if angle:
        log.info("deskewed by %.2f deg", angle)
    img = imaging.enhance(img)
    img = imaging.resize_cap(img, args.max_side)
    strips = imaging.tile_vertical(img, args.tiles, args.tile_overlap)
    log.info("preprocessed: %dx%d, %d tile(s)", img.shape[1], img.shape[0], len(strips))
    return strips


def transcribe(args) -> tuple[str, str]:
    """Run transcription. Returns (language, transcript_body)."""
    log = get_logger("transcribe")
    provider = get_provider(args.provider)
    glossary_block = prompts.glossary_block(load_glossary(args.glossary))

    img = imaging.load(args.image)
    log.info("loaded %s: %dx%d", args.image, img.shape[1], img.shape[0])
    strips = preprocess(img, args)

    parts = []
    for i, strip in enumerate(strips, start=1):
        if args.tiles > 1:
            prompt = prompts.TRANSCRIBE_USER_TILED.format(
                tiles=args.tiles, index=i, glossary_block=glossary_block)
        else:
            prompt = prompts.TRANSCRIBE_USER.format(glossary_block=glossary_block)
        log.info("tile %d/%d: %dx%d, est. %d tokens (%s)", i, len(strips),
                 strip.shape[1], strip.shape[0],
                 imaging.estimate_tokens(strip, "gemini" if args.provider == "gemini" else "qwen"),
                 args.provider)
        kwargs = {"temperature": 0.2, "model": args.model}
        if args.provider == "gemini" and args.media_resolution:
            kwargs["media_resolution"] = args.media_resolution
        elif args.media_resolution:
            log.warning("--media-resolution is Gemini-only, ignoring for %s", args.provider)
        parts.append(provider.transcribe_image(
            imaging.to_jpeg_bytes(strip, quality=95), "image/jpeg", prompt,
            prompts.TRANSCRIBE_SYSTEM, **kwargs))

    body = "\n\n".join(parts)

    if args.self_correct:
        log.info("self-correct pass")
        full = imaging.to_jpeg_bytes(img, quality=95)
        body = provider.chat(
            [{"role": "system", "content": prompts.SELF_CORRECT_SYSTEM},
             {"role": "user", "content": [
                 {"type": "text", "text": prompts.SELF_CORRECT_USER.format(transcript=body)},
                 {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(full).decode()}"}},
             ]}],
            temperature=0.2, model=args.model,
        )

    language = args.lang or detect_language(body)
    return language, body


def detect_language(body: str) -> str:
    """Extract detected language from the 'Jazyk: X' line; 'unknown' fallback."""
    m = re.search(r"^Jazyk:\s*(\S+)", body, re.MULTILINE)
    return m.group(1) if m else "unknown"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    configure("transcribe", verbose=args.verbose, debug=args.debug)
    log = get_logger("transcribe")

    if not Path(args.image).exists():
        log.error("image not found: %s", args.image)
        return 1

    try:
        language, body = transcribe(args)
    except ProviderError as e:
        log.error("%s", e)
        return 1

    frontmatter = "\n".join([
        "---",
        f"source: {Path(args.image).name}",
        f"language: {language}",
        f"provider: {args.provider}",
        f"model: {args.model}",
        f"tiles: {args.tiles}",
        f"date: {dt.datetime.now().isoformat(timespec='seconds')}",
        "---",
    ])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"{frontmatter}\n\n## Transkripce\n\n{body.strip()}\n", encoding="utf-8")
    log.info("wrote %s (language=%s, %d chars)", out, language, len(body))
    return 0


if __name__ == "__main__":
    sys.exit(main())
