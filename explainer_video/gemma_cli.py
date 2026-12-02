from __future__ import annotations

import argparse
import json
import sys

from explainer_video.config import Settings
from explainer_video.gemma import GemmaClient
from explainer_video.gemma_project import GemmaProject, project_path
from explainer_video.tts import TTSClient


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemma-project",
        description=(
            "Create and continue a saved Gemma 4 story-planning conversation. "
            "The generate-tts command submits voiceover text and downloads audio."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser(
        "create", help="Create a project and generate its complete story."
    )
    create.add_argument("--project", required=True, help="Unique lowercase project ID.")
    create.add_argument("--topic", required=True, help="Explainer topic.")
    create.add_argument(
        "--duration-minutes",
        type=float,
        required=True,
        help="Target runtime; stories are divided into chapters of up to five minutes.",
    )

    for command_name, help_text in (
        ("generate-story", "Generate the full story if the create request was incomplete."),
        ("chat", "Continue the saved interactive project chat."),
        ("generate-bible", "Extract the Story Bible and locks from the full story."),
        ("next-chapter", "Generate and validate the next missing visual chapter."),
        ("all-chapters", "Generate all remaining visual chapters in order."),
        ("next-voiceover", "Generate voiceover for the next chapter after all scenes exist."),
        ("all-voiceover", "Generate scene-matched voiceover for all chapters."),
        ("compile-prompts", "Compile final image prompts after voiceover is complete."),
        ("generate-tts", "Send the complete voiceover text to the configured TTS API."),
        ("status", "Show saved project progress and the next required stage."),
    ):
        command = commands.add_parser(command_name, help=help_text)
        command.add_argument("--project", required=True, help="Saved project ID.")
    return parser


def run(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    if args.command == "create":
        client = GemmaClient(settings)
        project = GemmaProject.create(
            settings,
            args.project,
            args.topic,
            args.duration_minutes,
        )
        story = project.generate_full_story(client)
        print(f"Complete story saved for project {args.project}.")
        print(f"Story length: {len(story.split())} words.")
        print(f"Project files: {project_path(settings.gemma_projects_dir, args.project)}")
        return 0

    project = GemmaProject.load(settings, args.project)
    if args.command == "status":
        print(json.dumps(project.status(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "chat":
        _chat_loop(project, GemmaClient(settings))
        return 0
    if args.command == "generate-story":
        story = project.generate_full_story(GemmaClient(settings))
        print(f"Complete story saved ({len(story.split())} words).")
        return 0
    if args.command == "generate-bible":
        bible = project.create_story_bible(GemmaClient(settings))
        print(f"Story Bible saved: {bible['title']}")
        return 0
    if args.command == "next-chapter":
        result = project.generate_next_chapter(GemmaClient(settings))
        if result is None:
            print("All planned visual chapters are already generated.")
            return 0
        chapter = result["chapter"]
        print(
            f"Chapter {chapter['chapter_num']} saved "
            f"({len(result['compiled_scenes'])} scenes)."
        )
        return 0
    if args.command == "all-chapters":
        generated = project.generate_all_chapters(GemmaClient(settings))
        print(f"Generated {len(generated)} visual chapter(s).")
        for result in generated:
            chapter = result["chapter"]
            print(
                f"Chapter {chapter['chapter_num']}: "
                f"{len(result['compiled_scenes'])} scenes"
            )
        return 0
    if args.command == "next-voiceover":
        result = project.generate_next_voiceover(GemmaClient(settings))
        if result is None:
            print("All chapter voiceovers are already generated.")
            return 0
        print(
            f"Chapter {result['chapter_num']} voiceover saved for "
            f"{len(result['scene_voiceovers'])} scenes."
        )
        return 0
    if args.command == "all-voiceover":
        generated = project.generate_all_voiceovers(GemmaClient(settings))
        print(f"Generated voiceover for {len(generated)} chapter(s).")
        if project.status()["full_voiceover_ready"]:
            print("Full scene-matched voiceover script is ready.")
        return 0
    if args.command == "compile-prompts":
        prompts = project.compile_prompts()
        print(f"Compiled {len(prompts)} final image prompts.")
        return 0
    if args.command == "generate-tts":
        def report_job(job_id: str, wait_seconds: float, words: int) -> None:
            print(f"TTS job: {job_id}")
            print(f"Voiceover: {words} words.")
            if wait_seconds:
                print(
                    f"Estimated generation wait: {wait_seconds:.0f} seconds "
                    "before the first status check."
                )
            else:
                print("Checking the TTS job status immediately.")

        def report_status(status: dict[str, object]) -> None:
            print(f"TTS job status: {status.get('status', 'unknown')}")

        result = project.generate_voiceover_audio(
            TTSClient(settings),
            on_job_created=report_job,
            on_status=report_status,
        )
        print(f"Downloaded WAV and SRT for TTS job {result.job_id}.")
        print(f"Project files: {project.path / '06_tts'}")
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
        if reply.finish_reason == "length":
            print(
                "Warning: Gemma stopped at its configured output-token limit.",
                file=sys.stderr,
            )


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
