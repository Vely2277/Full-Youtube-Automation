from __future__ import annotations

import argparse
import json
import logging
import sys

from explainer_video.api import ServiceClient
from explainer_video.config import Settings
from explainer_video.editor import assemble_project_video
from explainer_video.gemma import GemmaClient
from explainer_video.gemma_project import GemmaProject
from explainer_video.gemma_prompts import MODE_OPTIONS, normalize_mode
from explainer_video.gemma_workflow import count_words
from explainer_video.tts import TTSClient


def _choose_mode(mode_choice: str | None) -> str:
    if mode_choice is not None:
        return normalize_mode(mode_choice)

    print("Select a story mode:")
    for number, (_, label) in MODE_OPTIONS.items():
        print(f"  {label} = {number}")
    while True:
        choice = input("Choose a mode number (1-4): ").strip()
        if choice in MODE_OPTIONS:
            return normalize_mode(choice)
        print("Invalid choice. Enter a number from 1 to 4.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemma-project",
        description=(
            "Build a long-form story project from a title, target runtime, and "
            "optional story notes."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser(
        "create", help="Create a story brief and an optional story-notes file."
    )
    create.add_argument("--project", required=True, help="Unique lowercase project ID.")
    create.add_argument("--title", required=True, help="Story title.")
    create.add_argument(
        "--duration-minutes",
        type=float,
        required=True,
        help="Target story runtime in minutes.",
    )
    create.add_argument(
        "--mode",
        choices=tuple(MODE_OPTIONS),
        help="Mode number: 1 documentary, 2 story, 3 fiction, 4 what-if. "
        "If omitted, choose interactively.",
    )

    command_help = {
        "generate-story": "Write the story from its title and optional notes.",
        "generate-bible": "Extract the fixed art, character, and setting Bible.",
        "plan-chapters": "Plan chapters and slice the story using exact anchors.",
        "generate-narration": "Write and validate one continuous narration script.",
        "split-narration": "Submit full-script TTS, then split narration by exact anchors.",
        "generate-scenes": "Generate the next chapter's exact-text visual scenes.",
        "all-scenes": "Generate every remaining chapter's scenes in order.",
        "compile-prompts": "Generate visuals for timed scenes and compile image prompts.",
        "generate-scene-assets": "Generate, depth-check, and render each scene prompt.",
        "assemble-video": "Join rendered scenes and mux the complete narration.",
        "plan-audio": "Generate and validate the whole-project audio plan.",
        "review-audio": "Audit the saved audio plan and safely apply valid patches.",
        "search-download-audio": "Search, rank, and download top CC0 assets for the reviewed plan.",
        "start-tts": "Submit the full narration file to TTS without waiting.",
        "collect-tts": "Resume the saved TTS job and download WAV and SRT.",
        "run-all": "Run story, scenes, and prompt compilation when TTS timing is ready.",
        "chat": "Continue the saved project conversation.",
        "status": "Show saved project progress and the next required stage.",
    }
    for name, help_text in command_help.items():
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--project", required=True, help="Saved project ID.")
        if name == "generate-scene-assets":
            command.add_argument(
                "--scene-ids",
                nargs="+",
                help="Process only the listed scene IDs, in project order.",
            )
        if name == "assemble-video":
            command.add_argument(
                "--overwrite",
                action="store_true",
                help="Replace the existing final video.",
            )
        if name == "plan-audio":
            command.add_argument(
                "--overwrite",
                action="store_true",
                help="Replace the existing validated audio plan.",
            )
        if name == "search-download-audio":
            command.add_argument(
                "--max-results-per-query",
                type=int,
                default=5,
                help="Maximum provider results to inspect for each search term.",
            )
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
        mode = _choose_mode(getattr(args, "mode", None))
        project = GemmaProject.create(
            settings,
            args.project,
            args.title,
            args.duration_minutes,
            mode=mode,
        )
        brief = json.loads(
            (project.path / "00_brief.json").read_text(encoding="utf-8")
        )
        print(f"Project created: {project.metadata['project_id']}")
        mode_number = next(
            number
            for number, (mode_name, _) in MODE_OPTIONS.items()
            if mode_name == mode
        )
        print(f"Mode: {MODE_OPTIONS[mode_number][1]} ({mode_number})")
        print(f"Optional story notes: {project.path / '00_research.txt'}")
        print("Optionally add story details, character notes, or research before generating.")
        print(
            f"Targets: story {brief['story_target_words']} words; "
            f"narration {brief['narration_target_words']} words."
        )
        return 0

    project = GemmaProject.load(settings, args.project)
    if args.command == "status":
        print(json.dumps(project.status(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "plan-audio":
        plan_path = project.plan_audio(
            GemmaClient(settings),
            overwrite=args.overwrite,
        )
        print(f"Validated whole-project audio plan saved: {plan_path}")
        return 0
    if args.command == "review-audio":
        result = project.review_audio(GemmaClient(settings))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.command == "search-download-audio":
        result = project.search_download_audio(
            max_results_per_query=args.max_results_per_query,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result["missing_cues"] else 0
    if args.command == "chat":
        _chat_loop(project, GemmaClient(settings))
        return 0
    if args.command == "generate-story":
        story = project.generate_story(GemmaClient(settings))
        print(
            f"Accepted story: {count_words(story)} words. "
            f"Saved to {project.path / '01_story.md'}."
        )
        print("\n--- Story ---\n")
        print(story, flush=True)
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
        prompts = project.compile_prompts(GemmaClient(settings))
        print(f"Compiled {len(prompts)} scene image prompts.")
        return 0
    if args.command == "generate-scene-assets":
        assets = project.generate_scene_assets(
            ServiceClient(settings),
            gemma_client=GemmaClient(settings),
            scene_ids=getattr(args, "scene_ids", None),
        )
        print(f"Generated or verified {len(assets)} scene asset sets.")
        return 0
    if args.command == "assemble-video":
        output_path = assemble_project_video(
            project.path,
            settings,
            overwrite=args.overwrite,
        )
        print(f"Final video saved: {output_path}")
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
        if prompts is None:
            print(
                "Scene drafts are ready. Collect the completed TTS SRT before "
                f"compiling the timed image prompts (next stage: "
                f"{project.status()['next_stage']})."
            )
            return 0
        print(f"Gemma workflow complete through {len(prompts)} image prompts.")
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
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = _parser()
    args = parser.parse_args()
    try:
        raise SystemExit(run(args))
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
