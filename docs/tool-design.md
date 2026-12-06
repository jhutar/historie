# Historie — Handwritten Historical Document Digitization Tools

Pipeline for transcribing and translating scanned handwritten historical
documents (urbáře, matriky, 16.-17. century chancery script) using
multimodal LLMs.

## Goals

- Best possible transcript quality: process images at max native resolution.
- Provider-pluggable: AI Router (default) today, Gemini later, more later.
- Cheap local preprocessing (OpenCV) before any API call.
- Outputs are Markdown files under `transcribed/`, later converted to HTML
  and published as GitHub Pages.

## Pipeline

```
scan.jpg
  → tools/prepare.py     → p1.jpg, p2.jpg (full-res crops) + regions.json
  → tools/transcribe.py  → transcript.md  (original language, verbatim)
  → tools/translate.py   → translation.md (modern Czech)
```

A later wrapper script walks a directory of scans, uses the manifests, and
places outputs under `transcribed/<book_id>/<page>/`. Tools themselves stay
single-input / single-output.

## Directory layout

```
historie/
  tools/
    pyproject.toml         # uv-managed project
    historie/              # shared library package
      __init__.py
      providers.py         # BaseProvider, AIRouterProvider, GeminiProvider
      imaging.py           # OpenCV preprocessing: rotate, deskew, CLAHE,
                           #   margin crop, frame crop, tile split, token estimation
      io.py                # glossary loading, Markdown writer
      logsetup.py          # logging config (file DEBUG, stderr WARNING)
      prompts.py           # shared prompt templates (Czech)
    prepare.py             # CLI: scan → page crops + regions.json
    transcribe.py          # CLI: image → transcript.md
    translate.py           # CLI: transcript.md → translation.md
    tests/
      test_imaging.py
      test_providers.py
      test_prepare.py
  glossary/
    glossary.json          # [{old, modern, note}] historical names/terms
  transcribed/
    <book_id>/<page>/
      regions.json
      p1.jpg, p2.jpg
      p1_transcript.md, p2_transcript.md
      p1_translation.md, p2_translation.md
  docs/
    tool-design.md
```

`<book_id>` = filename prefix before `__NNNN`; `<page>` = the `NNNN`
(e.g. `zao_ol1545_..._stare_mesto` / `0003`).

## Shared library design

### `providers.py`

```python
class BaseProvider(ABC):
    name: str
    token_scheme: str            # 'qwen' | 'gemini', for token estimation
    supports_media_resolution: bool
    @abstractmethod
    def chat(self, messages, *, temperature=0.2, max_tokens=None, **kw) -> str: ...
    def transcribe_image(self, image_bytes, mime, prompt, system, **kw) -> str: ...
```

- `AIRouterProvider` — `openai` SDK, `base_url=https://api.airouter.ch/v1`,
  key from `AIROUTER_API_KEY`. Image = base64 `data:` URL in `image_url`
  content part.
- `GeminiProvider` — `google-genai` SDK, key from `GEMINI_API_KEY`. Inline
  base64 image, text prompt placed BEFORE image (official best practice).
  Supports `media_resolution` passthrough (Gemini 3+).
- Lazy imports: SDK imported only when provider selected.
- Retries: 3 attempts, exponential backoff (1s, 2s, 4s) on API/network
  errors only. Everything else fails fast.
- Registry: `get_provider(name) -> BaseProvider`; new backend = 1 class +
  1 dict entry. Class attrs `token_scheme` / `supports_media_resolution`
  let CLIs adapt without provider-name checks.
- Log at INFO: model, provider, estimated input tokens, response length,
  latency.

### `imaging.py` (OpenCV + numpy)

- `load(path) -> np.ndarray` — EXIF auto-rotate.
- `rotate(img, deg)` — manual `--rotate {0,90,180,270}`.
- `deskew(img) -> (img, angle)` — min-area rectangle on ink mask; applied
  only if |angle| < 5° (safety).
- `enhance(img) -> img` — grayscale + CLAHE (clipLimit 2.0, 8x8 tiles).
- `page_bbox(img) -> (x, y, w, h)` — paper area excluding dark scanner
  frame: column/row with >50% pixels darker than 128 = frame. Applied
  first in prepare.py and transcribe.py (frame wastes tokens, confuses model).
- `crop_dark_frame(img, gutter_cut=None) -> (img, bbox | None)` — page_bbox +
  slice wrapper; `gutter_cut=(left, right)` from `find_page_gutter` tightens
  the x-bounds to the paper start per side when it sits deeper than the frame
  edge.
- `paper_bbox(img) -> (x, y, w, h) | None` — bright-paper/page region for
  photos: column/row belongs to paper when ≥ 40% of its pixels are brighter
  than 160. Fully-paper images (flatbed scans, blank pages) → None. Trims
  the dark table ramp that photos of books show toward the photo edge.
- `content_bbox(img) -> (x, y, w, h)` — paper region when `paper_bbox`
  finds one (book photos), else Otsu ink bbox (scan-like images).
- `crop_margins_bbox(img, padding) -> (crop, bbox)` — via `content_bbox`;
  paper crops keep only ≤ 8px pad (paper edge is the natural margin) so
  dark photo-edge ramps stay out of the crop; ink crops keep full padding.
- `crop_margins(img, padding) -> img` — `crop_margins_bbox` wrapper.
- `_column_ink_profile(img) -> np.ndarray` — shared primitive: smoothed
  per-column ink profile over the Otsu ink mask (pixel counts, Gaussian 15px).
  Used by both `find_gutter` and `find_page_gutter`, so the two detections
  never drift apart.
- `find_gutter(img) -> x | None` — sewn-fold detection, landscape spreads
  only (w > h; portraits → None). Column ink profile smoothed with a
  Gaussian; low-ink runs (below 10% of median column ink) found in the
  central band (25-75% width); the paper fold = darkest ridge between two
  runs each ≥ min_gutter/2 wide, with inked flanks outside (image edges do
  not count), near center (35-65% width). Returns fold x or None.
- `find_page_gutter(img, min_gutter) -> (left_cut, right_cut)` — binding-gutter
  detection for single pages: edge-anchored run of near-saturated ink
  (≥ 50% of column) at least `min_gutter` wide on either image edge (the dark
  fold shadow where the page curves into the binding). Returns the absolute x
  where paper begins per side, None when no qualifying band; all-dark images
  → both None. Cut cannot land in text: handwriting columns stay far below
  the 50% ink level.
- `split_spread(img, min_gutter) -> list[np.ndarray]` — landscape (w > h)
  images split at the fold when found, else at the middle; portraits are
  single pages returned untouched. `split_at` forces a coordinate.
- `tile_vertical(img, n, overlap=0.10) -> list[np.ndarray]` — N horizontal
  strips with overlap; n=1 → [img].
- `resize_cap(img, max_side) -> img` — downscale only if needed.
- `cap_pixels(img, max_pixels) -> img` — downscale so `h*w <= max_pixels`.
  transcribe.py applies it per strip for Qwen-scheme providers before
  encoding: server downscales to `max_pixels` anyway, so this is lossless
  in quality and keeps the base64 payload under airouter's body limit
  (413 on full-res scans).
- `estimate_tokens(img, provider) -> int` —
  - Qwen: `ceil(h/28)*ceil(w/28)/4 + 2` after max_pixels (1,003,520)
    downscale math.
  - Gemini: `ceil(w/768)*ceil(h/768) * 258`.
- `to_jpeg_bytes(img, quality=90) -> bytes`

### `logsetup.py`

- File handler: `tools/logs/<tool>.log`, always DEBUG.
- stderr handler: WARNING by default; `--verbose` → INFO; `--debug` → DEBUG.
- Format: `%(asctime)s %(levelname)s %(name)s: %(message)s`.

### `prompts.py`

- `TRANSCRIBE_SYSTEM` (Czech): expert on 16.-17. c. Central European
  manuscripts (German, Latin, Czech chancery script); transcribe verbatim,
  preserve original spelling, mark illegible as `[?]`, detect language.
- `TRANSCRIBE_USER`: image + instruction → frontmatter (language, notes) +
  transcript body.
- `TRANSCRIBE_USER_TILED`: per-tile variant; emits the `Jazyk:` line and
  instructs to skip lines cut at strip edges (< 50% visible).
- `TRANSCRIBE_USER_TILED_CONTEXT`: used for tiles 2+; embeds the
  transcripts of all previous tiles (`{previous}`) as context so text
  spanning tile borders (narrow table columns, multi-line entries) stays
  consistent. Tells the model not to repeat content from previous tiles
  and not to emit a second `Jazyk:` line.
- `SELF_CORRECT_USER`: transcript + image → fix against image.
- `TRANSLATE_SYSTEM` / `TRANSLATE_USER`: transcript → modern Czech
  translation + notes section (uncertain readings, glossary hits).
- Glossary (`glossary/glossary.json`) injected into both transcribe and
  translate prompts as name disambiguation list.

## Tool: `prepare.py`

Scan → full-resolution page crops + manifest.

```
prepare.py --image X.jpg --out-dir D [--margin 40] [--min-gutter 50]
           [--no-split] [--split-at X] [--rotate 0|90|180|270]
           [--no-trim-gutter] [--debug] [--verbose]
```

Steps: load (EXIF) → manual rotate → crop dark frame, tightened to the
binding-gutter fold on single pages via `find_page_gutter` → deskew → split
decision → per-page margin crop (paper/content bbox) → save full-res JPEG
crops from the ORIGINAL (pre-enhancement) image.

Split decision: portrait (w ≤ h) = single page; landscape (w > h) = spread,
split at the sewn fold when `find_gutter` detects one, otherwise at the
middle. `--no-split` forces a single page; `--split-at X` forces a
coordinate.

Gutter trim: every image treated as a single page (portrait or `--no-split`)
has `find_page_gutter` locate the dark fold shadow (band of ≥ `--min-gutter`
wide near-saturated ink) on either edge; the dark-frame crop is then
tightened to the paper start on that side — the incomplete page part (fold
curvature + shadow) is cut away exactly at the stitch, never into text.
Detector misses or light shadows → frame crop decides alone. `--no-trim-gutter`
disables the trim. Spreads halves are unaffected: the split already lands on
the fold.

Outputs in `--out-dir`:
- `<stem>_p1.jpg`, `<stem>_p2.jpg` (or just `_p1` for single page)
- `<stem>_regions.json`:

```json
{
  "source": "zao_..._0003.jpg",
  "width": 4266,
  "height": 3243,
  "deskew_angle": 0.573,
  "regions": [
    {"id": "p1", "bbox": [120, 95, 2010, 3050], "output": "zao_..._0003_p1.jpg"},
    {"id": "p2", "bbox": [2280, 90, 1980, 3060], "output": "zao_..._0003_p2.jpg"}
  ]
}
```

`bbox` = `[x, y, w, h]` in original image coordinates. Single page = 1
region (uniform downstream).

Failure modes: seam detection can miss a fold on bleed-heavy scans or
photos without a visible stitching line → landscape falls back to a middle
split (decision + measured x logged at INFO); `--no-split` forces single
page; `--split-at X` forces manual coordinate.

## Tool: `transcribe.py`

Image → verbatim transcript in original language.

```
transcribe.py --image X.jpg --out Y.md
              --provider {airouter,gemini} --model M
              [--lang de|la|cs]          # skip language detection
              [--tiles N]                 # horizontal strips, default 1
              [--tile-overlap 0.10]
              [--max-side PX]             # downscale cap, default none
              [--media-resolution N]      # Gemini only, warn-ignored elsewhere
              [--self-correct]            # modular 2nd pass
              [--rotate 0|90|180|270]
              [--debug] [--verbose]
```

Flow per tile: preprocess (rotate → deskew → enhance → resize cap) →
provider.transcribe_image → collect. Tile 1 uses `TRANSCRIBE_USER_TILED`;
tiles 2+ use `TRANSCRIBE_USER_TILED_CONTEXT`, whose prompt embeds the
transcripts of all previous tiles (their output, joined in order) so later
tiles can anchor on already-read text — important for narrow table columns
whose content flows across several strips. Per-tile prompt instructs:
"line cut at strip edge → include only if >50% visible" (avoids duplicate
lines in overlap) and, for tiles 2+, "do not repeat content already
present in previous tiles". Tiles merged in order.

Output `Y.md`:

```markdown
---
source: zao_..._0003_p1.jpg
language: de            # detected or forced via --lang
provider: airouter
model: Qwen3.8
tiles: 3
date: 2026-01-01T12:00:00
---

## Transkripce

<verbatim transcript, original spelling, [?] markers>
```

`--self-correct`: second call with transcript + image, "fix against image";
result replaces body. Off by default.

Language: detected in the same call (no separate detection pass) unless
`--lang` given.

## Tool: `translate.py`

Transcript → modern Czech translation. Text-only call (no image).

```
translate.py --input Y.md --out Z.md
             --provider {airouter,gemini} --model M
             [--glossary glossary/glossary.json]
             [--debug] [--verbose]
```

Output `Z.md`:

```markdown
---
source_transcript: p1_transcript.md
language: de
provider: airouter
model: Qwen3.8
date: ...
---

## Moderní český překlad

<translation>

## Poznámky

- uncertain readings, glossary hits, archaic terms explained
```

## Glossary

`glossary/glossary.json`:

```json
[
  {"old": "Špiklice", "modern": "Nová Seninka", "note": "historický název vs. moderní"}
]
```

Seed entry above; grows over time. Injected into transcribe (place-name
disambiguation) and translate (name mapping) prompts.

## Provider research notes (2026-07)

- AI Router (https://airouter.ch/docs.html): OpenAI-compatible,
  `https://api.airouter.ch/v1`, `Authorization: Bearer`. Vision models:
  `Qwen3.8` (native vision, default), `DeepSeek-V4-Flash` (text-only,
  images auto-routed to Qwen3.8 via "vision augmentation").
- Qwen vision tokenization (https://docs.qwencloud.com/developer-guides/run-and-scale/token-counting):
  `image_tokens = ceil(h/28)*ceil(w/28)/4 + 2`; image downscaled to fit
  `max_pixels` (default 1,003,520 px) first. A 4266x3243 scan → ~1148x873
  effective at default cap → tiling is the main quality lever.
- Gemini (https://ai.google.dev/gemini-api/docs/image-understanding):
  fixed 768x768 px tiles, 258 tokens/tile; `media_resolution` param
  (Gemini 3+) caps tokens per image; put text prompt before image;
  inline base64 limit 20 MB.
- Historical handwriting + LLMs (https://arxiv.org/html/2410.24034v1):
  prompting strategy (plain vs context vs correction) worth only 1-2pp;
  model quality dominates.

## Quality techniques (design decisions)

- Tiling (`--tiles`): shrinks each input under provider pixel caps so more
  native pixels survive. Primary quality/cost dial for both providers.
- Margin crop + spread split (`prepare.py`): removes billed empty space,
  separates 2-page scans. Full-res crops.
- Per-line sub-images: REJECTED. Token math shows 14× more tokens on Qwen,
  catastrophic on Gemini tile formula; 40 calls/page; layout context lost;
  unreliable line detection on degraded scans.
- `--self-correct`: optional 2nd pass, modular.
- `temperature 0.2` for transcription stability.
- Token estimation logged at INFO per request (quality/cost visibility).
- Evaluation: no gold transcriptions exist → manual spot-check by owner;
  `[?]` markers surface low-confidence spots.

## Error handling & logging

- Fail fast everywhere except API calls: 3 retries, exponential backoff
  (1s/2s/4s) on network/API errors.
- Missing API key → immediate clear error.
- Logging: file `tools/logs/<tool>.log` always DEBUG; stderr WARNING
  default, `--verbose` INFO, `--debug` DEBUG.

## Dependencies (uv, managed in `tools/`)

- `opencv-python-headless`, `numpy` — preprocessing
- `openai` — AI Router client
- `google-genai` — Gemini client (lazy import)
- `pytest` — dev
