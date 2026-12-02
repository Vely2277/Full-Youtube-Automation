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

## Gemma 4 story and chat planning

Gemma planning is a separate workflow from image generation and rendering. Configure
the OpenAI-compatible Gemma Chat Completions endpoint in the private `.env` file:

```dotenv
GEMMA_API_BASE_URL=https://your-gemma-service.example/v1
GEMMA_API_TOKEN=your-gemma-token
GEMMA_MODEL=gemma-4
GEMMA_API_TIMEOUT_SECONDS=600
GEMMA_MAX_TOKENS=16384
GEMMA_PROJECTS_DIR=workspace/gemma_projects
TTS_API_BASE_URL=https://your-current-cloudflare-host.trycloudflare.com
```

Use the exact model identifier configured by the hosted server for `GEMMA_MODEL`.
The base URL should be the API base, normally ending in `/v1`; the OpenAI SDK
requests `/chat/completions`. Gemma has its own token and URL settings, separate
from the Z-Image-Turbo and depth credentials. Do not commit `.env`.

The system keeps the entire ordered system/user/assistant message list locally and
sends it with every Chat Completions request. This is client-managed conversation
history; the endpoint does not retain a session. llama-server may reuse cached
prompt prefixes for speed, but the application does not rely on that cache for
memory. History is never silently truncated. If the full request exceeds the
context configured on the hosted Gemma 4 server, the API error is reported and the
saved conversation remains available. Keep the server context configured for the
intended 128k window.

## Story-planning workflow

The stages are deliberately ordered. `create` writes the complete story first and
does not generate a Story Bible, chapter scenes, narration, images, or video:

```powershell
python run_gemma.py create --project rooftop-garden `
  --topic "How rooftop gardens help cities" --duration-minutes 30
```

If the story call reaches its output-token limit, it is not saved as complete.
Increase `GEMMA_MAX_TOKENS` and retry that stage:

```powershell
python run_gemma.py generate-story --project rooftop-garden
```

After the full story is saved, derive the Story Bible and locks, then generate every
chapter's visual scenes. Chapter scenes contain visual prompts and stable IDs only;
they do not contain narration.

```powershell
python run_gemma.py generate-bible --project rooftop-garden
python run_gemma.py all-chapters --project rooftop-garden
```

Only after all visual chapters exist, generate scene-matched voiceover. The CLI
generates narration chapter by chapter, validates that every scene ID appears
exactly once and in order, and writes a continuous script. Finally, Python compiles
image prompts from the fixed art style, setting lock, character locks, scene visual
prompt, and optional temporary state override:

```powershell
python run_gemma.py all-voiceover --project rooftop-garden
python run_gemma.py compile-prompts --project rooftop-garden
python run_gemma.py generate-tts --project rooftop-garden
python run_gemma.py status --project rooftop-garden
```

Projects are saved under `GEMMA_PROJECTS_DIR` (default `workspace/gemma_projects`).
The main artifacts are `01_full_story.md`, `02_story_bible.json`,
`03_raw_chapters/`, `03_scenes.json`, `04_voiceover_chapters/`,
`04_voiceover_scenes.json`, `04_full_voiceover_script.txt`, and
`05_image_prompts.json`. TTS downloads are stored under `06_tts/` with their job
ID, and `06_tts_job.json` records job state and artifact paths. Character IDs use
readable numbered forms such as `CHAR_1_MARCUS`; Python validates every character
and setting reference before accepting scenes. A deliberate scene-specific
outfit/state change belongs in `state_override`, so it can take precedence over
the stable visual lock.

Gemma responses use JSON Schema where structured output is required and are
validated again in Python. Invalid structured output is retried once and then
reported explicitly. `chat` can continue the saved conversation at any point:

```powershell
python run_gemma.py chat --project rooftop-garden
```

Type `/exit` to leave. This planning phase creates text and final image prompts
only. `generate-tts` is the next separate production step; it sends the existing
`04_full_voiceover_script.txt` as the multipart `file` field to
`POST /generate-file`. Set `TTS_API_BASE_URL` to the current Cloudflare base URL
without adding `/generate-file`. The TTS service chooses its configured default
voice; this client does not override the voice. It estimates the first status
check as `max(0, 0.3 × script word count − 60)` seconds, then checks the job every
five seconds until it completes or fails. On completion, it downloads and
validates both WAV and SRT before saving them. The SRT may contain word-level cues
or phrase-level fallback cues, depending on Whisper output. This step does not
yet align subtitle cues to scene IDs or render/assemble video.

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

