# Brush-Reveal Explainer Video

A local Python CLI that calls an image-generation API and a depth-estimation API, then renders a foreground-first brush reveal, a black-and-white hold, and a top-to-bottom color wipe to H.264 MP4. It can also skip image generation and start from a local image.

The renderer runs on the laptop. It does not expose a server or create public tunnels; both API services must already be reachable at the URLs you configure.

## Requirements - My requirements

- Windows with Python 3.10 or newer (Python 3.13 is recommended for current binary wheels)
- Network access to the configured image and depth API services
- Python dependencies from `requirements.txt`; `imageio-ffmpeg` supplies the FFmpeg binary

From PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` and set `IMAGE_API_BASE_URL`, `IMAGE_API_TOKEN`, and `DEPTH_API_BASE_URL`. The image API key is required and is sent by the OpenAI SDK as a bearer token. `DEPTH_API_TOKEN` is optional and is sent only to the configured depth service. Keep `.env` private.

## Gemma story workflow

Gemma projects use the OpenAI-compatible Chat Completions endpoint. Configure
`GEMMA_API_BASE_URL` (normally ending in `/v1`), `GEMMA_API_TOKEN`, `GEMMA_MODEL`,
`GEMMA_API_TIMEOUT_SECONDS`, `GEMMA_PROJECTS_DIR`, and
`GEMMA_WORDS_PER_MINUTE` in `.env`. The default speaking rate is 145 words per
minute. Each request allows up to 5,000 reasoning tokens and sets a 9,000-token
total generation limit, leaving at least 4,000 tokens for the final answer when
the full reasoning budget is used. Per-request reasoning budgets require a
llama.cpp server at or after commit `b9982`.

Each workflow stage is sent with its original prompt and the required project
source files; prior stage conversations are not replayed for generation. Completed
requests and responses are saved locally; truncated or repeated partial output
is discarded. The explicit `chat` command uses its saved conversation history.

Gemma CLI commands report each request start, retry, and response duration. The
client consumes streamed response chunks internally so long generations keep
reverse proxies active; it discards reasoning-channel chunks and assembles only
answer text. The CLI does not print partial tokens: accepted story text is printed
after validation and saved as `01_story.md`. While a request is pending, it prints
a waiting heartbeat every 30 seconds.

Create a project using the story title and target runtime. If `--mode` is omitted,
the CLI displays a numbered menu: 1 Documentary, 2 Story adaptation, 3 Fiction,
4 What-if. You can also pass the number directly. Add optional story details or
research to `00_research.txt`; the story can be generated from the title alone.

```powershell
python run_gemma.py create --project rooftop-garden `
  --title "The Hidden Rooftop Garden" --duration-minutes 30 --mode 1
```

The ordered stages and their CLI commands are:

```powershell
python run_gemma.py generate-story --project rooftop-garden
python run_gemma.py generate-bible --project rooftop-garden
python run_gemma.py plan-chapters --project rooftop-garden
python run_gemma.py generate-narration --project rooftop-garden
python run_gemma.py split-narration --project rooftop-garden
python run_gemma.py all-scenes --project rooftop-garden
python run_gemma.py collect-tts --project rooftop-garden
python run_gemma.py compile-prompts --project rooftop-garden
python run_gemma.py generate-scene-assets --project rooftop-garden
python run_gemma.py status --project rooftop-garden
```

`split-narration` submits the complete narration to TTS first, then asks Gemma for
exact chapter anchors while TTS runs. Pass `--skip-tts` to defer submission.
`run-all` can generate scene drafts while TTS runs, but timed prompt compilation
waits until the completed WAV and SRT have been collected. Scene image/depth
generation is a separate, resumable command because it makes one image and one
depth API request per final scene. Run `collect-tts` after the TTS job finishes and
before `compile-prompts`; `run-all` reports that same next step when the SRT is
still pending.

The workflow writes optional notes to `00_research.txt`, `00_brief.json`, `01_story.md`,
`02_bible.json`, `03_chapters.json`, `03_chapter_stories/`,
`04_full_script.txt`, `04_chapter_split.json`, `05_narration/`, `05_tts/`,
`05_tts_job.json`, `06_scenes/`, `06_scenes_manifest.json`, `06_visuals.json`,
`07_image_prompts.json`, and `08_scene_assets/`. The brief uses the configured
words-per-minute rate; story length is targeted at 1.2 times the narration word
target. Story acceptance is within ±15% of target and narration within ±10%.
Repeated output is stopped while streaming. Truncated or repeated responses are
discarded and retried once from the original prompt; other invalid responses may
receive up to three retries. Failed partial output is not saved as conversation
history or as a project artifact. Narration word-count retries add the measured
count, accepted range, and target to the original prompt and request a full rewrite,
not a continuation.

Chapter plans use exact story openings to slice the source story without loss.
Narration is written as one complete script, then split using exact openings. Each
chapter's scene text must cover the narration's words exactly once and in order,
and its metadata must use valid Bible IDs. Python compares normalized words and
restores the source narration's original punctuation and spacing before saving.
Visual descriptions are not requested in this first scene-generation step.

After TTS collection, `compile-prompts` compares every narration word in order
against the word-level SRT, maps scene passages to cue timestamps, and merges any
scene range shorter than three seconds into an adjacent scene. Gemma then generates
one visual description for each finalized scene, using its measured duration and
the previous image for continuity. Python validates the scene IDs and descriptions
and caches them in `06_visuals.json`, so rerunning prompt compilation does not
repeat successful visual requests. `07_image_prompts.json` includes each final
scene's `start_time_ms`, `end_time_ms`, and `duration_ms` (plus seconds fields)
alongside its compiled image prompt. A narration/SRT mismatch or non-word-level
SRT fails explicitly. Python compiles image prompts from the locked art style,
setting and character descriptions, temporary state, and the scene-specific visual
description; narration is never included in the image prompt.

`generate-scene-assets` sends each compiled prompt individually to the configured
image API in three resumable passes: it first generates, validates, and saves every
source PNG; then generates and saves each matching depth map; finally, it renders
all scene videos locally. Assets are stored under
`08_scene_assets/Cxx_Sxxx/`. A generated image is confirmed in the command output
only after its saved PNG can be decoded at the configured dimensions. Image and
depth requests retry up to three times after the initial attempt when the service
fails or returns invalid image data; if all four attempts fail, the command stops
with an explicit error and preserves assets already saved for the next run.
Completed stage outputs are reused on reruns, and renders are written to temporary
files before being saved, so a failed later stage does not require regenerating
earlier assets. Each asset folder records its source scenes, prompt, and timing;
assets are reused only when that manifest still matches, preventing pre-merge or
out-of-date renders from being mistaken for the current scene. The image API
receives the compiled text prompt only; it does not receive character or setting
reference images. Audio mood/SFX cue generation is defined in the prompt suite but
is not part of this active workflow.

Scene render duration comes from the timed scene start and end. The animation
phases use these duration tiers, in draw / B&W hold / color wipe / final hold
order: short (3.0 to under 4.5 seconds) 40/15/17/28%; medium (4.5 through 8 seconds)
35/13/27/25%; long (over 8 seconds) 32/13/27/28%. Frame boundaries are rounded
from the absolute scene timestamps, and phase frames use largest-remainder
allocation so their total exactly matches the scene's frame budget.

Use the saved project chat or inspect progress with:

```powershell
python run_gemma.py chat --project rooftop-garden
python run_gemma.py status --project rooftop-garden
```

Type `/exit` to leave chat. The TTS service uses its configured default voice;
`TTS_API_BASE_URL` is the base URL without `/generate-file`. The job is persisted
and polled only when `collect-tts` is run. Completed WAV and SRT files are
validated before being saved. Scene timing is included in the prompt manifest;
assembling the final multi-scene video remains a separate editor step.

## API contract

Set `IMAGE_API_BASE_URL` to the OpenAI-compatible API base URL, including `/v1` (for example, `https://your-image-service.example/v1`). The OpenAI SDK calls its Images generations route. `DEPTH_API_BASE_URL` is combined with `DEPTH_API_PATH` (default `/depth-checker`).

### Image generation

Image generation uses the OpenAI Python SDK with `client.images.generate`. The request uses the model, prompt, and configured size, and asks for base64 output:

```json
{
  "model": "z-image-turbo",
  "prompt": "A simple 2D vector explainer illustration",
  "size": "1024x576",
  "response_format": "b64_json"
}
```

The API key is read from `IMAGE_API_TOKEN`; set it in your local `.env`. The model defaults to `z-image-turbo`; change `IMAGE_MODEL` if your service expects a different identifier. The returned `data[0].b64_json` is decoded into the source image.

### Depth estimation

The client sends a multipart POST with the normalized source PNG in the `file` field. The default expected response is a single-channel, 8-bit grayscale PNG, normalized from 0 to 255. JSON base64 or URL responses are also accepted. Returned depth maps are resized locally to match the source dimensions if needed.

The normalized depth convention must be checked against a sample: by default, higher values are treated as nearer foreground. Set `DEPTH_INVERT=true` (or use `--depth-invert`) if the service uses the opposite polarity. Depth helps order local regions from near to far; it is not treated as an object-segmentation map.

## Run

Generate a source image, request its depth map, and render:

```powershell
python -m explainer_video --prompt "A clean 2D vector explainer scene with a person in a garden"
```

Run the prompt saved in `prompt.json`:

```powershell
python run_prompt.py
```

Additional CLI options are passed through to the pipeline, for example:

```powershell
python run_prompt.py --output .\outputs\garden.mp4 --overwrite
```

The B&W drawing phase defaults to 5 seconds and can be changed per run:

```powershell
python run_prompt.py --drawing-duration 8 --drawing-regions 40
```

Use an existing local image instead (depth estimation and rendering still run):

```powershell
python -m explainer_video --input-image .\scene_01.png --output .\outputs\scene_01.mp4
```

The source and normalized depth PNG are saved alongside the MP4 as `<output>_source.png` and `<output>_depth.png`. Existing MP4s are not overwritten unless `--overwrite` is supplied. For example:

```powershell
python -m explainer_video --prompt "Minimal vector explainer scene" `
  --width 1280 --height 720 --fps 30 `
  --depth-threshold 0.55 --brush-radius 6 --brush-stride 4 `
  --points-per-frame 1200 --color-wipe-frames 48 `
  --output .\outputs\scene_01.mp4
```

All rendering values also have `.env` defaults. Width and height must be even 16:9 dimensions; the initial defaults are 1024x576 at 24 FPS for faster testing. Use 1280x720 for HD.

## What the render does

1. Obtains a color image, fits it to the configured 16:9 dimensions, and saves the normalized source PNG.
2. Requests and validates a grayscale depth image, resizing it to the exact source dimensions when required.
3. Creates a complete color/depth-aware SLIC partition, merges tiny regions into adjacent pieces, extracts source ink contours, and orders pieces foreground-to-background with nearby spatial ordering.
4. Draws each region locally on a paper-colored canvas: source ink contours first, then clipped directional brush strokes inside the region. The B&W phase has a configurable fixed frame budget (5 seconds by default); it contains no frame-wide reveal boundary.
5. Holds the completed grayscale/edge scene, then runs the single top-to-bottom color wipe. The last raw frame and final hold frames use the original normalized source pixels.
6. Streams frames directly to FFmpeg as H.264 MP4 (`yuv420p`); no temporary frame sequence is created. FFmpeg failures are reported.

The raw final frame is the exact normalized source image. H.264 `yuv420p` is a lossy, chroma-subsampled format, so the final frame decoded from the MP4 cannot be guaranteed to be pixel-identical. The saved source PNG is the pixel-exact reference.

SLIC image regions are local visual pieces, not semantic object masks: a character can be split into several regions. This CPU-only renderer makes the drawing localized and avoids a screen-wide B&W sweep, but does not guarantee one complete region per real-world object.

## Useful options

- `--show-brush-tip`: draw a small tip indicator during brush passes.
- `--no-wipe-line`: omit the highlight at the color-wipe boundary.
- `--source-output` / `--depth-output`: choose diagnostic image paths.
- `--drawing-duration`: B&W drawing time in seconds (default: 5).
- `--drawing-regions`: target number of local drawing regions (default: 40).
- `--depth-invert` / `--no-depth-invert`: override `.env` depth polarity.
- `--overwrite`: replace an existing MP4 output.

The main tuning settings are `DRAWING_DURATION_SECONDS`, `DRAWING_REGION_COUNT`, `DEPTH_THRESHOLD`, `BRUSH_RADIUS`, `BRUSH_STRIDE`, `POINTS_PER_FRAME`, `BW_HOLD_FRAMES`, `COLOR_WIPE_FRAMES`, `FPS`, `WIDTH`, `HEIGHT`, and `OUTPUT_PATH`.

## Tests

```powershell
python -m unittest discover -s tests -v
```

