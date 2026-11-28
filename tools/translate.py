#!/usr/bin/env python3
"""Translate a transcript (original language) to modern Czech Markdown."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

from historie import prompts
from historie.logsetup import configure, get_logger
from historie.providers import PROVIDERS, ProviderError, get_provider


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="transcript .md from transcribe.py")
    p.add_argument("--out", required=True, help="output translation .md path")
    p.add_argument("--provider", choices=sorted(PROVIDERS), default="airouter")
    p.add_argument("--model", required=True)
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


def parse_transcript(path: Path) -> tuple[str, str]:
    """Split a transcript .md into (language from frontmatter, body)."""
    text = path.read_text(encoding="utf-8")
    language = "unknown"
    body = text
    m = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    if m:
        lm = re.search(r"^language:\s*(\S+)", m.group(1), re.MULTILINE)
        if lm:
            language = lm.group(1)
        body = text[m.end():].lstrip("\n")
    body = re.sub(r"^##\s+Transkripce\s*\n", "", body, count=1)
    return language, body.strip()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    configure("translate", verbose=args.verbose, debug=args.debug)
    log = get_logger("translate")

    src = Path(args.input)
    if not src.exists():
        log.error("transcript not found: %s", src)
        return 1

    language, transcript = parse_transcript(src)
    log.info("loaded %s: language=%s, %d chars", src.name, language, len(transcript))

    provider = get_provider(args.provider)
    prompt = prompts.TRANSLATE_USER.format(
        language=language, transcript=transcript,
        glossary_block=prompts.glossary_block(load_glossary(args.glossary)))
    try:
        result = provider.chat(
            [{"role": "system", "content": prompts.TRANSLATE_SYSTEM},
             {"role": "user", "content": prompt}],
            temperature=0.2, model=args.model,
        )
    except ProviderError as e:
        log.error("%s", e)
        return 1

    frontmatter = "\n".join([
        "---",
        f"source_transcript: {src.name}",
        f"language: {language}",
        f"provider: {args.provider}",
        f"model: {args.model}",
        f"date: {dt.datetime.now().isoformat(timespec='seconds')}",
        "---",
    ])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"{frontmatter}\n\n{result.strip()}\n", encoding="utf-8")
    log.info("wrote %s (%d chars)", out, len(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
