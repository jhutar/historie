"""Shared I/O helpers for historie CLIs: glossary loading, Markdown output."""

from __future__ import annotations

import json
from pathlib import Path


def load_glossary(path: str | None) -> list[dict]:
    """Load glossary entries; empty list if path None or missing."""
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def write_output(path: str | Path, frontmatter: dict[str, str], body: str) -> Path:
    """Write a Markdown file with YAML-style frontmatter and body."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fm = "".join(f"{k}: {v}\n" for k, v in frontmatter.items())
    out.write_text(f"---\n{fm}---\n\n{body.strip()}\n", encoding="utf-8")
    return out
