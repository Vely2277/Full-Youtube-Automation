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

Edit `.env` and set `DEPTH_API_BASE_URL` and `DEPTH_API_TOKEN`. The same token
authenticates image generation, depth estimation, job polling, and result
downloads. Configure the service routes with `IMAGE_API_PATH` and
`DEPTH_API_PATH`; keep `.env` private.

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
python run_gemma.py assemble-video --project rooftop-garden
python run_gemma.py status --project rooftop-garden
```

To process only a few scenes without starting the rest of the project, pass
scene IDs. The selected scenes retain their original project order:

```powershell
python run_gemma.py generate-scene-assets --project rooftop-garden --scene-ids S023 S010 S019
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

`generate-scene-assets` sends one job at a time to the configured asynchronous
image/depth API in three resumable passes: it first generates, validates, and
saves every source PNG; then generates and saves each matching depth map; finally,
it renders all selected scene videos locally. Each accepted job is polled by its
job ID and its result is downloaded before the next job starts. Image jobs are
strictly sequential; the entire image pass completes before the depth pass starts.
Polling waits are 30, 15, 10, 10, then 5 seconds repeatedly for the first image;
later images use 5, 5, 5, then 3 seconds repeatedly. Depth jobs use a 1.5-second
interval. Pending job IDs and poll progress are saved beside each scene, so
restarting the command resumes accepted jobs instead of submitting duplicates.
Assets are stored under
`08_scene_assets/Cxx_Sxxx/`. A generated image is confirmed in the command output
only after its saved PNG can be decoded at the configured dimensions. Each
service client serializes submission, polling, and download, and the project
pipeline starts the next scene only after the current result is saved. A terminal
job failure or ambiguous submission failure stops immediately instead of sending
a replacement request; rerun after resolving the service issue. Recoverable
poll/download errors reuse the saved job ID, and invalid completed image data can
be retried up to three times after the initial attempt.
Completed stage outputs are reused on reruns, and renders are written to temporary
files before being saved, so a failed later stage does not require regenerating
earlier assets. Each asset folder records its source scenes, prompt, and timing;
assets are reused only when that manifest still matches, preventing pre-merge or
out-of-date renders from being mistaken for the current scene. The image API
receives the compiled text prompt only; it does not receive character or setting
reference images. Audio planning and review are available as separate production
Gemma stages and do not block this render workflow.

### Whole-project audio planning and review

After TTS, scene timing, visuals, and image prompts are ready, the project CLI
can create and validate a whole-project audio plan with the saved audio prompt.
Review it with the unchanged master review prompt:

```powershell
python -m explainer_video.gemma_cli plan-audio --project what-if-born-whale
python -m explainer_video.gemma_cli review-audio --project what-if-born-whale
```

The validated plan is saved to `10_audio\audio_plan.json`. Raw planner and
reviewer responses are retained as numbered `audio_script_validation_N.txt`
and `audio_review_validation_N.txt` files before parsing. Review conversation
context is kept in the single project file
`10_audio\audio_review_context.json` and supplied on the next review call.
Python verifies complete item/field audit coverage, source quotes, plan text,
stable targets, and expected-old-value guards; it applies the patch set only
when the complete result passes the normal audio-plan validator. Use
`--overwrite` with `plan-audio` only when intentionally replacing the saved
plan. The project status reports `audio_next_stage` separately, so planning
does not block the existing scene-render or narration-only video workflow.

After review, search and download the top-ranked CC0 result for every planned
cue:

```powershell
python run_gemma.py search-download-audio --project what-if-born-whale
```

The project-scoped `10_audio\sounds` folder stores downloaded files,
`audio_candidates.json` metadata, Soundfetch manifests, and
`audio_assignments.json`. Search metadata is retained locally so it can also be
searched without contacting a provider:

```powershell
python -m explainer_video.audio_library local-search `
  --sounds-dir workspace\gemma_projects\what-if-born-whale\10_audio\sounds `
  --query "greenhouse door creak"
```

Automatic selection is restricted to CC0. PDM results stay in the local catalog
until their original-source public-domain status has been confirmed; conditional
licenses are excluded. Results are ranked by how many cue search terms they
match, metadata text relevance, and provider rank, then the first eligible CC0
result is downloaded directly into `sounds`. Missing CC0 results are reported
instead of silently treating the cue as assigned. This stage does not mix or
render audio; those remain separate editor work.

Every audio-planning request includes the full [`audio_transitions.txt`](./audio_transitions.txt)
catalog. The planner and audio-library search validate selected transition IDs
against that catalog, and optional scene-bridge cues become audio search queries.
This is planning and asset discovery only: the final-video editor does not yet
render these transition choices.

Soundfetch is pinned to the inspected 0.5.0 beta commit. It searches Openverse
first and uses Internet Archive only when a query returns no eligible Openverse
result. Only CC0 and Public Domain Mark (PDM) candidates are retained; CC BY,
noncommercial, unknown, and other conditional licenses are excluded. PDM
candidates require a separate explicit confirmation that the original source
establishes public-domain status before manual download. Inspect the original landing page; Openverse
aggregates metadata and does not certify the underlying license.
The review catalog exposes only eligible candidates; Soundfetch's append-only
search manifest also keeps excluded provider results for auditability.
Source URLs, license metadata, Soundfetch JSONL manifests, and a local SHA-256
are retained in the chosen library directory. The hash identifies the downloaded
file; it does not independently certify its license or origin.

For manual review or PDM downloads, the standalone library commands remain
available:

```powershell
python -m explainer_video.audio_library search `
  --plan-file workspace\gemma_projects\what-if-born-whale\10_audio\whole_project_test_plan.json `
  --library-dir workspace\gemma_projects\what-if-born-whale\10_audio\library
python -m explainer_video.audio_library list `
  --library-dir workspace\gemma_projects\what-if-born-whale\10_audio\library
python -m explainer_video.audio_library approve `
  --library-dir workspace\gemma_projects\what-if-born-whale\10_audio\library --candidate CANDIDATE_ID
python -m explainer_video.audio_library download `
  --library-dir workspace\gemma_projects\what-if-born-whale\10_audio\library --candidate CANDIDATE_ID
```

For a PDM candidate, inspect its original source/landing page first and add
`--confirm-pdm-source` to the approval command only if that source confirms
public-domain status. Soundfetch 0.5.0 is a beta and upstream does not release-test
Windows; installation and import were verified locally with Python 3.13. This
stage only discovers and downloads licensed assets. It does not mix or place
them, and it does not alter narration or production Gemma behavior.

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
validated before being saved. Scene timing is included in the prompt manifest. `assemble-video` validates that
the rendered clips match the saved, contiguous scene timing and the full
narration WAV duration, then joins the clips in project order and muxes the WAV
as the only audio track. It saves `09_final_video.mp4` without overwriting an
existing file; pass `--overwrite` to replace it. The status command reports
`assemble-video` as the next stage until that output exists.

## API contract

`DEPTH_API_BASE_URL` is the shared service origin. The client joins it with
`IMAGE_API_PATH` (default `/image-generation`) and `DEPTH_API_PATH` (default
`/depth-checker`). Both POST routes require `DEPTH_API_TOKEN` and return HTTP
202 with a `job_id`, `job_type`, and queued status. The client polls
`GET /jobs/{job_id}` until the job is completed, then downloads
`GET /jobs/{job_id}/result`. The token is sent to these same-origin routes; no
service-provided URL is followed.

### Image generation

The image POST uses JSON containing `prompt`, `model`, `size`, and `steps`. The
model defaults to `Z-Image-Turbo`, the size follows `WIDTH` and `HEIGHT`, and
steps is 4. The result endpoint must return encoded image data that the local
image decoder can read; it is normalized and saved as PNG.

### Depth estimation

The depth POST sends the normalized source PNG as multipart field `file`. Its
result endpoint returns a single-channel, 8-bit grayscale PNG, normalized from
0 to 255. Returned depth maps are resized locally to match the source dimensions
if needed.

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

