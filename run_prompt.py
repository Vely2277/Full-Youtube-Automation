from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent
PROMPT_FILE = PROJECT_DIR / "prompt.json"


def load_prompt(path: Path = PROMPT_FILE) -> str:
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"Cannot read prompt file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in {path}: {exc}") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("prompt"), str):
        raise SystemExit(f"{path} must contain a string field named 'prompt'.")

    prompt = payload["prompt"].strip()
    if not prompt:
        raise SystemExit(f"The 'prompt' field in {path} cannot be empty.")
    return prompt


def main() -> None:
    command = [
        sys.executable,
        "-m",
        "explainer_video",
        "--prompt",
        load_prompt(),
        *sys.argv[1:],
    ]
    result = subprocess.run(command, cwd=PROJECT_DIR, check=False)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
