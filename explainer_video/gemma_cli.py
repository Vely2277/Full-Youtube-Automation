from __future__ import annotations

import argparse
import json
import sys

from explainer_video.api import ServiceClient
from explainer_video.config import Settings
from explainer_video.gemma import GemmaClient
from explainer_video.gemma_project import GemmaProject
from explainer_video.gemma_workflow import count_words
from explainer_video.gemma_prompts import MODES
from explainer_video.tts import TTSClient


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemma-project",
        description=(
            "Build a documentary project from validated research through a full "
            "narration, chapter scenes, and compiled image prompts."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser(
        "create", help="Create a project brief and an empty research text file."
    )
    create.add_argument("--project", required=True, help="Unique lowercase project ID.")
    create.add_argument("--title", required=True, help="Documentary title.")
    create.add_argument(
        "--duration-minutes",
        type=float,
        required=True,
        help="Target spoken runtime in minutes.",
    )
    create.add_argument(
        "--mode",
        choices=sorted(MODES),
        default="documentary",
        help="Prompt mode for the story, narration, and visuals.",
    )
    create.add_argument(
        "--style-hint",
        default="none",
        help="Optional art-style direction used when Gemma builds the Bible.",
    )

    command_help = {
        "generate-story": "Write the story from the validated research file.",
        "generate-bible": "Extract the fixed art, character, and setting Bible.",
        "plan-chapters": "Plan chapters and slice the story using exact anchors.",
        "generate-narration": "Write and validate one continuous narration script.",
        "split-narration": "Submit full-script TTS, then split narration by exact anchors.",
        "generate-scenes": "Generate the next chapter's exact-text visual scenes.",
        "all-scenes": "Generate every remaining chapter's scenes in order.",
        "compile-prompts": "Compile scene image prompts using the locked Bible.",
        "generate-scene-assets": "Generate, depth-check, and render each scene prompt.",
        "start-tts": "Submit the full narration file to TTS without waiting.",
        "collect-tts": "Resume the saved TTS job and download WAV and SRT.",
        "run-all": "Run the complete Gemma workflow through image-prompt compilation.",
        "chat": "Continue the saved project conversation.",
        "status": "Show saved project progress and the next required stage.",
    }
    for name, help_text in command_help.items():
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--project", required=True, help="Saved project ID.")
        if name in {"split-narration", "run-all"}:
            command.add_argument(
                "--skip-tts",
                action="store_true",
                help="Do not submit TTS in this run; start it separately later.",
            )
    return parser


def run(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    if args.command == "create":
        project = GemmaProject.create(
            settings,
            args.project,
            args.title,
            args.duration_minutes,
            mode=args.mode,
            style_hint=args.style_hint,
        )
        brief = json.loads(
            (project.path / "00_brief.json").read_text(encoding="utf-8")
        )
        print(f"Project created: {project.metadata['project_id']}")
        print(f"Research file: {project.path / '00_research.txt'}")
        print("Add your validated research to that file before generating the story.")
        print(
            f"Targets: story {brief['story_target_words']} words; "
            f"narration {brief['narration_target_words']} words."
        )
        return 0

    project = GemmaProject.load(settings, args.project)
    if args.command == "status":
        print(json.dumps(project.status(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "chat":
        _chat_loop(project, GemmaClient(settings))
        return 0
    if args.command == "generate-story":
        story = project.generate_story(GemmaClient(settings))
        print(f"Accepted story: {count_words(story)} words.")
        return 0
    if args.command == "generate-bible":
        bible = project.generate_bible(GemmaClient(settings))
        print(
            f"Accepted Bible: {len(bible['characters'])} characters, "
            f"{len(bible['settings'])} settings."
        )
        return 0
    if args.command == "plan-chapters":
        chapters = project.plan_chapters(GemmaClient(settings))
        print(f"Accepted chapter plan with {len(chapters)} exact story slices.")
        return 0
    if args.command == "generate-narration":
        narration = project.generate_narration(GemmaClient(settings))
        print(f"Accepted full narration: {count_words(narration)} words.")
        return 0
    if args.command == "split-narration":
        tts_client = None if args.skip_tts else TTSClient(settings)
        chapters = project.split_narration(
            GemmaClient(settings),
            tts_client=tts_client,
        )
        print(f"Saved {len(chapters)} exact narration chapter files.")
        if tts_client is not None:
            print("The full-script TTS job was submitted; it runs while later stages continue.")
        return 0
    if args.command == "generate-scenes":
        result = project.generate_scene_chapter(GemmaClient(settings))
        if result is None:
            print("All chapter scenes are already generated.")
        else:
            print(
                f"Accepted chapter {len(list((project.path / '06_scenes').glob('C*.json')))} "
                f"with {len(result['scenes'])} scenes."
            )
        return 0
    if args.command == "all-scenes":
        generated = project.generate_all_scene_chapters(GemmaClient(settings))
        print(f"Generated {len(generated)} scene chapter(s).")
        return 0
    if args.command == "compile-prompts":
        prompts = project.compile_prompts()
        print(f"Compiled {len(prompts)} scene image prompts.")
        return 0
    if args.command == "generate-scene-assets":
        assets = project.generate_scene_assets(ServiceClient(settings))
        print(f"Generated or verified {len(assets)} scene asset sets.")
        return 0
    if args.command == "start-tts":
        submission = project.start_tts(TTSClient(settings))
        print(
            f"TTS job {submission.job_id} is {submission.status}; "
            f"{submission.word_count} words, estimated initial wait "
            f"{submission.estimated_wait_seconds:.0f} seconds."
        )
        return 0
    if args.command == "collect-tts":
        result = project.collect_tts(TTSClient(settings))
        print(f"Downloaded WAV and SRT for TTS job {result.job_id}.")
        return 0
    if args.command == "run-all":
        tts_client = None if args.skip_tts else TTSClient(settings)
        prompts = project.run_workflow(
            GemmaClient(settings),
            tts_client=tts_client,
        )
        print(f"Gemma workflow complete through {len(prompts)} image prompts.")
        if tts_client is not None:
            print("TTS was submitted but not waited on; run collect-tts later.")
        return 0
    raise ValueError(f"Unknown command: {args.command}")


def _chat_loop(project: GemmaProject, client: GemmaClient) -> None:
    print(
        f"Continuing project {project.metadata['project_id']}. "
        "Type /exit to end. Full saved conversation is sent with each request."
    )
    while True:
        try:
            user_message = input("You> ").strip()
        except EOFError:
            print()
            return
        except KeyboardInterrupt:
            print()
            return
        if user_message.lower() in {"/exit", "/quit", "exit", "quit"}:
            return
        if not user_message:
            continue
        reply = project.send_chat(client, user_message)
        print(f"Gemma> {reply.content}")


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        raise SystemExit(run(args))
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
