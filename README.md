# Historie — Handwritten Historical Document Digitization Tools

Pipeline for transcribing and translating scanned handwritten historical
documents (urbáře, matriky, 16.–17. century chancery script) using
multimodal LLMs.

```
scan.jpg
  → prepare.py     → p1.jpg, p2.jpg (full-res crops) + regions.json
  → transcribe.py  → transcript.md  (original language, verbatim)
  → translate.py   → translation.md (modern Czech)
```

Architecture and design decisions: see [docs/tool-design.md](docs/tool-design.md).

## Requirements

- Python 3.14+ and [uv](https://docs.astral.sh/uv/)
- API key for [AI Router](https://airouter.ch) (default provider):
  `AIROUTER_API_KEY`
- Optional: `GEMINI_API_KEY` when using the Gemini provider

## Setup

```bash
cd tools
uv python install 3.14   # only needed if uv Python downloads are set to 'manual'
uv sync
```

All commands below run from `tools/`.

## 1. Trim — prepare.py

Crops margins, splits 2-page spreads, and writes full-resolution JPEG page
crops plus a JSON manifest.

```bash
uv run prepare.py --image ../scan.jpg --out-dir out/prepared
```

Output (in `--out-dir`):

- `scan_p1.jpg`, `scan_p2.jpg` — full-res crops (only `_p1` if single page)
- `scan_regions.json` — manifest with crop bboxes in original coordinates

## 2. Transcribe — transcribe.py

Sends each page crop (or tile) to the model and writes a verbatim transcript
in the original language with Markdown frontmatter.

```bash
uv run transcribe.py --image out/prepared/scan_p1.jpg --out out/transcripts/scan_p1.md --model Qwen3.8
```

Output `Y.md`: frontmatter (source, detected language, provider, model,
tile count, date) + `## Transkripce` verbatim body. Unreadable words are
marked `[?]`; the detected language appears as a `Jazyk: ...` line.

Tips:

- Big scans → raise `--tiles` (e.g. `--tiles 3`). Each tile is transcribed
  separately and merged; estimated token cost is logged at INFO.
- Known language → pass `--lang de` to skip detection.
- Glossaries: `--glossary ../glossary/glossary.json` improves place-name
  recognition in both transcribe and translate.

## 3. Translate — translate.py

Text-only call: transcript → modern Czech translation plus notes section.

```bash
uv run translate.py --input out/transcripts/scan_p1.md --out out/translations/scan_p1.md --model Qwen3.8 --glossary ../glossary/glossary.json
```

Output `Z.md`: frontmatter (source transcript, language, provider, model,
date) + `## Moderní český překlad` and `## Poznámky` sections.

## Development

From `tools/`:

```bash
uv run pytest        # run the test suite
uv run ruff check .  # lint
```

- Tests cover imaging, providers, prepare pipeline, and prompt/transcript
  parsing. No network calls.
- Lint findings can be auto-fixed with `uv run ruff check --fix .`.
- Logs go to `tools/logs/<tool>.log` (DEBUG) regardless of CLI verbosity.

## Poznámky

* Nová Seninka search link: <https://digi.archives.cz/da/searchlink/9AEAE7116D9A60E9E992A83E81854E20>
