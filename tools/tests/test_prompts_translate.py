"""Unit tests for prompts and translate transcript parsing."""


from historie import prompts
from translate import parse_transcript


def test_glossary_block_empty():
    assert prompts.glossary_block([]) == ""


def test_glossary_block_formats_entries():
    block = prompts.glossary_block([
        {"old": "Špiklice", "modern": "Nová Seninka", "note": "příklad"},
        {"old": "X", "modern": "Y"},
    ])
    assert "- Špiklice = Nová Seninka — příklad" in block
    assert block.endswith("- X = Y")
    assert "Slovník" in block


def test_transcribe_user_tiled_format():
    s = prompts.TRANSCRIBE_USER_TILED.format(tiles=3, index=2, glossary_block="")
    assert "3 díly" in s or "díl 2" in s


def test_transcribe_user_tiled_context_passes_previous():
    prev = "Jazyk: de\nprvní řádek"
    s = prompts.TRANSCRIBE_USER_TILED_CONTEXT.format(
        tiles=3, index=2, previous=prev, glossary_block="")
    assert "díl 2" in s
    assert "první řádek" in s
    assert "Předchozí díly" in s


SAMPLE = """---
source: p1.jpg
language: de
provider: airouter
model: Qwen3.8
tiles: 1
date: 2026-01-01T00:00:00
---

## Transkripce

Jazyk: de
Einiger Text
"""


def test_parse_transcript(tmp_path):
    f = tmp_path / "t.md"
    f.write_text(SAMPLE)
    language, body = parse_transcript(f)
    assert language == "de"
    assert body.startswith("Jazyk: de")
    assert "Transkripce" not in body


def test_parse_transcript_no_frontmatter(tmp_path):
    f = tmp_path / "t.md"
    f.write_text("plain text only\n")
    language, body = parse_transcript(f)
    assert language == "unknown"
    assert body == "plain text only"
