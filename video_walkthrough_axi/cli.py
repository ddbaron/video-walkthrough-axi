"""Command-line interface for creating and reading evidence bundles."""

import argparse
import math
import os
import shlex
import shutil
import sys
from pathlib import Path

from . import __version__
from .hooks import AGENTS, PROGRAM, bundle_directories, last_session
from .schema import (
    DEFAULT_EVENT_FIELDS,
    DEFAULT_OVERVIEW_FIELDS,
    EVENT_FIELDS,
    OVERVIEW_FIELDS,
    TEXT_LIMIT,
)

EXAMPLES = {
    "prepare": ("recording.mp4 --out bundle", "recording.mp4 --out bundle --ocr auto"),
    "inspect": ("bundle --from 0 --to 15", "bundle --from 0 --to 15 --kind frame --limit 5"),
    "overview": ("bundle", "bundle --fields counts,frames"),
    "contact-sheet": ("bundle", "bundle --from 10 --to 30"),
    "frame": ("bundle --at 12", "bundle --at 12 --crop 40,60,200,100"),
    "walkthrough": ("bundle", "bundle --ocr on"),
    "setup": ("hooks --agent claude", "hooks --agent codex"),
}
ASR_URL_ENV = "VIDEO_WALKTHROUGH_ASR_URL"
ASR_MODEL_ENV = "VIDEO_WALKTHROUGH_ASR_MODEL"


def output(values: dict) -> None:
    import toon_format

    print(toon_format.encode(values))


class EvidenceParser(argparse.ArgumentParser):
    def error(self, message):
        command = self.prog.rsplit(" ", 1)[-1]
        example = EXAMPLES.get(command)
        if self.prog.endswith("setup hooks"):
            example = ("--agent claude",)
        if message.startswith("unrecognized arguments:"):
            flags = ", ".join(self._option_string_actions)
            guidance = f"Valid flags for {self.prog}: {flags}."
        elif example:
            guidance = f"Try {self.prog} {example[0]}."
        else:
            guidance = f"Choose a command: {', '.join(EXAMPLES)}."
        output({"error": message, "help": guidance})
        self.exit(2)

    def parse_args(self, args=None, namespace=None):
        parsed, extras = self.parse_known_args(args, namespace)
        if extras:
            command = parsed.command
            target = self.command_parsers.get(command, self)
            if command == "setup":
                target = target.command_parsers[parsed.action]
            target.error(f"unrecognized arguments: {' '.join(extras)}")
        return parsed


def parse_time(value: str) -> float:
    try:
        if ":" not in value:
            result = float(value)
        else:
            parts = value.split(":")
            if len(parts) not in (2, 3):
                raise ValueError
            leading = [int(p) for p in parts[:-1] if p.isascii() and p.isdigit()]
            seconds = float(parts[-1])
            if len(leading) != len(parts) - 1 or not 0 <= seconds < 60:
                raise ValueError
            if len(leading) == 2 and leading[1] >= 60:
                raise ValueError
            result = sum(x * 60**i for i, x in enumerate(reversed([*leading, seconds])))
        if result < 0 or not math.isfinite(result):
            raise ValueError
        return result or 0.0
    except (ValueError, OverflowError) as error:
        raise argparse.ArgumentTypeError("use non-negative seconds, MM:SS, or HH:MM:SS") from error


def parse_crop(value: str) -> tuple[int, int, int, int]:
    try:
        x, y, width, height = (int(v) for v in value.split(","))
        if min(x, y) < 0 or min(width, height) < 1:
            raise ValueError
        return x, y, width, height
    except ValueError as error:
        raise argparse.ArgumentTypeError("use X,Y,W,H with positive width and height") from error


def parse_limit(value: str) -> int:
    try:
        result = int(value)
        if not 1 <= result <= 100:
            raise ValueError
        return result
    except ValueError as error:
        raise argparse.ArgumentTypeError("use a result limit between 1 and 100") from error


def parse_delta(value: str) -> float:
    try:
        result = float(value)
        if 0 <= result <= 1:
            return result or 0.0
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("use a changed-pixel fraction between 0 and 1")


def add_view_ocr(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--ocr",
        choices=("on", "off"),
        nargs="?",
        const="on",
        help="include stored OCR when on (default: off)",
    )


def add_fields(command, choices, default):
    def parse_fields(value):
        fields = tuple(dict.fromkeys(value.split(",")))
        invalid = set(fields) - set(choices)
        if invalid:
            raise argparse.ArgumentTypeError(
                f"unknown fields {', '.join(sorted(invalid))}; choose from {', '.join(choices)}"
            )
        return fields

    command.add_argument(
        "--fields",
        type=parse_fields,
        metavar="FIELD,...",
        help=f"select {', '.join(choices)} (default: {', '.join(default)})",
    )
    command.add_argument("--full", action="store_true", help="show complete text previews")


def parser() -> EvidenceParser:
    main = EvidenceParser(
        prog=PROGRAM,
        description="Turn local recordings into walkthrough evidence.",
        allow_abbrev=False,
    )
    main.add_argument("-v", "-V", "--version", action="version", version=__version__)
    main.add_argument("--all", action="store_true", help="list all bundles in the home view")
    commands = main.add_subparsers(dest="command")
    main.command_parsers = commands.choices

    def command(name, help):
        return commands.add_parser(
            name,
            help=help,
            description=help.capitalize() + ".",
            epilog="Examples:\n"
            + "\n".join(f"  {PROGRAM} {name} {example}" for example in EXAMPLES[name]),
            formatter_class=argparse.RawDescriptionHelpFormatter,
            allow_abbrev=False,
        )

    setup = command("prepare", "build or reuse an evidence bundle")
    setup.add_argument("file", type=Path, metavar="FILE")
    setup.add_argument("--out", type=Path, required=True, metavar="DIR", help="bundle directory")
    setup.add_argument(
        "--model",
        type=Path,
        metavar="DIR",
        help="local MLX Whisper model (ignores remote ASR environment defaults)",
    )
    setup.add_argument(
        "--asr-url",
        metavar="URL",
        help=f"private OpenAI-compatible STT base URL (defaults to {ASR_URL_ENV})",
    )
    setup.add_argument(
        "--asr-model",
        metavar="NAME",
        help=f"remote model name (defaults to {ASR_MODEL_ENV}; requires a URL)",
    )
    setup.add_argument(
        "--ocr",
        choices=("auto", "off"),
        default="off",
        help="auto uses Tesseract when installed (default: off)",
    )

    inspect = command("inspect", "page through a time window in a bundle")
    inspect.add_argument("bundle", type=Path, metavar="BUNDLE")
    inspect.add_argument("--from", dest="begin", required=True, type=parse_time, metavar="TIME")
    inspect.add_argument("--to", dest="end", required=True, type=parse_time, metavar="TIME")
    inspect.add_argument(
        "--limit",
        type=parse_limit,
        default=20,
        help="events per page, 1–100 (default: 20)",
    )
    inspect.add_argument("--cursor", help="continue using the same window and filters")
    inspect.add_argument(
        "--kind",
        choices=("frame", "speech"),
        help="return only this event kind (default: all kinds)",
    )
    inspect.add_argument(
        "--min-delta",
        type=parse_delta,
        metavar="FRACTION",
        default=0.0,
        help="minimum fraction of changed screen pixels for frame events, 0–1 (default: 0)",
    )
    add_view_ocr(inspect)
    add_fields(inspect, EVENT_FIELDS, DEFAULT_EVENT_FIELDS)

    summary = command("overview", "summarize recording metadata, counts and speech")
    summary.description = "Summarize the recording and group likely silence hallucinations."
    summary.add_argument("bundle", type=Path, metavar="BUNDLE")
    add_fields(summary, OVERVIEW_FIELDS, DEFAULT_OVERVIEW_FIELDS)

    sheets = command("contact-sheet", "save labeled thumbnail grids under bundle extracts")
    sheets.add_argument("bundle", type=Path, metavar="BUNDLE")
    sheets.add_argument(
        "--from",
        dest="begin",
        type=parse_time,
        metavar="TIME",
        help="first screen time to include (default: whole bundle)",
    )
    sheets.add_argument(
        "--to",
        dest="end",
        type=parse_time,
        metavar="TIME",
        help="last screen time to include (default: whole bundle)",
    )

    frame = command("frame", "extract a native screenshot from the original source")
    frame.description = "Save a timestamped PNG with a path relative to the bundle."
    frame.add_argument("bundle", type=Path, metavar="BUNDLE")
    frame.add_argument("--at", required=True, type=parse_time, metavar="TIME")
    frame.add_argument("--crop", type=parse_crop, metavar="X,Y,W,H", help="source pixel rectangle")

    draft = command("walkthrough", "print Markdown walkthrough steps to stdout")
    draft.add_argument("bundle", type=Path, metavar="BUNDLE")
    add_view_ocr(draft)

    integrations = command("setup", "install project session hooks")
    actions = integrations.add_subparsers(dest="action", required=True)
    integrations.command_parsers = actions.choices
    hooks = actions.add_parser(
        "hooks",
        description="Install or repair session hooks in the current project.",
        epilog=f"Examples: {PROGRAM} setup hooks --agent claude; "
        f"{PROGRAM} setup hooks --agent codex",
        help="install or repair project hooks",
        allow_abbrev=False,
    )
    hooks.add_argument("--agent", choices=tuple(AGENTS), required=True)
    actions.add_parser(
        "capture",
        help="record the current bundle count for the session hook",
        description="Record the current project's bundle count for the session hook.",
        epilog="Examples:\n"
        f"  {PROGRAM} setup capture\n"
        f"  (cd ~/projects/recording-review && {PROGRAM} setup capture)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    return main


HOME_LIMIT = 10


def command_line(command, *args):
    return f"{home_command()} {shlex.join([command, *map(str, args)])}"


def collapse_home(path: str) -> str:
    user_home = str(Path.home())
    if path == user_home:
        return "~"
    if path.startswith(user_home + "/"):
        return "~/" + shlex.quote(path[len(user_home) + 1 :])
    return shlex.quote(path)


def home_command() -> str:
    invoked = Path(sys.argv[0])
    if invoked.name != PROGRAM:
        return f"{collapse_home(sys.executable)} -m video_walkthrough_axi.cli"
    if os.path.dirname(sys.argv[0]):
        target = invoked.absolute()
    else:
        found = shutil.which(PROGRAM)
        target = Path(found).absolute() if found else invoked.absolute()
    return collapse_home(str(target))


def home(cli, *, all_bundles: bool = False):
    directory = Path.cwd()
    bundles = bundle_directories(directory)
    command = home_command()
    shown = bundles if all_bundles else bundles[:HOME_LIMIT]
    help_lines = [
        command_line("overview", bundles[0].relative_to(directory))
        if bundles
        else f"{command} prepare <recording> --out <bundle>",
    ]
    if len(bundles) > HOME_LIMIT and not all_bundles:
        help_lines.append(f"{command} --all")
    return {
        "bin": command,
        "description": cli.description,
        "total": len(bundles),
        "bundles": [str(path.relative_to(directory)) for path in shown],
        **({"last_session": snapshot} if (snapshot := last_session(directory)) else {}),
        "help": help_lines,
    }


def inspect_result(args):
    from .views import inspect_window

    include_ocr = args.ocr == "on"
    result = inspect_window(
        args.bundle.resolve(),
        args.begin,
        args.end,
        args.limit,
        args.cursor,
        kind=args.kind,
        min_delta=args.min_delta,
        include_ocr=include_ocr,
        fields=args.fields,
        full=args.full,
    )
    base = ["--from", args.begin, "--to", args.end, "--limit", args.limit]
    if args.kind:
        base += ["--kind", args.kind]
    if args.min_delta:
        base += ["--min-delta", args.min_delta]
    if args.ocr is not None:
        base += ["--ocr", args.ocr]
    flags = [*base]
    if args.fields:
        flags += ["--fields", ",".join(args.fields)]
    if args.full:
        flags += ["--full"]
    help_lines = []
    if cursor := result["next_cursor"]:
        help_lines.append(command_line("inspect", args.bundle, *flags, "--cursor", cursor))
    rows = [*result["events"], result["preceding_screen"] or {}]
    truncated = [
        text
        for text, marker in (("speech", "speech_truncated"), ("ocr", "ocr_truncated"))
        if has_truncated_text(rows, (text, marker))
    ]
    if not args.full and truncated:
        full_flags = [*base]
        if args.fields:
            full_fields = tuple(dict.fromkeys([*args.fields, *truncated]))
            full_flags += ["--fields", ",".join(full_fields)]
        cursor_flags = ["--cursor", args.cursor] if args.cursor else []
        help_lines.append(
            command_line("inspect", args.bundle, *full_flags, *cursor_flags, "--full")
        )
    help_lines.append(
        command_line("contact-sheet", args.bundle, "--from", args.begin, "--to", args.end)
    )
    result["help"] = help_lines
    return result


def has_truncated_text(rows, fields):
    return any(
        row.get(field) is True or len(row.get(field) or "") > TEXT_LIMIT
        for row in rows
        for field in fields
    )


def prepare_recording(args):
    from .bundle import prepare

    asr_url, asr_model = args.asr_url, args.asr_model
    if args.model is None:
        if asr_url is None:
            asr_url = os.getenv(ASR_URL_ENV)
        if asr_model is None:
            asr_model = os.getenv(ASR_MODEL_ENV)
    return prepare(
        args.file.resolve(),
        args.out.resolve(),
        args.model.resolve() if args.model is not None else None,
        args.ocr,
        asr_url=asr_url,
        asr_model=asr_model,
    )


def run_media_command(args):
    from .bundle import extract_frame
    from .views import contact_sheet, overview, walkthrough

    match args.command:
        case "prepare":
            result = prepare_recording(args)
            result["help"] = [command_line("overview", args.out)]
        case "inspect":
            result = inspect_result(args)
        case "overview":
            fields = args.fields or DEFAULT_OVERVIEW_FIELDS
            result = overview(args.bundle.resolve(), fields=fields, full=args.full)
            result["help"] = [command_line("contact-sheet", args.bundle)]
            if not args.full and has_truncated_text(result.get("speech", []), ("text",)):
                flags = ["--fields", ",".join(fields)] if args.fields else []
                result["help"].insert(0, command_line("overview", args.bundle, *flags, "--full"))
        case "contact-sheet":
            result = contact_sheet(args.bundle.resolve(), args.begin, args.end)
            result["help"] = (
                [f"{command_line('frame', args.bundle)} --at <timestamp>"]
                if result["frames"]
                else [command_line("overview", args.bundle)]
            )
        case "frame":
            result = extract_frame(args.bundle.resolve(), args.at, args.crop)
            result["help"] = [
                f"{command_line('frame', args.bundle)} --at <timestamp>",
                command_line("contact-sheet", args.bundle),
            ]
        case "walkthrough":
            print(walkthrough(args.bundle.resolve(), include_ocr=args.ocr == "on"), end="")
            return
    output(result)


def recovery(args, error):
    from .media import AsrError, BundleError, CropError, ToolError
    from .views import CursorError

    bundle_guidance = (
        f"Use a bundle directory containing its original manifest and evidence, or rebuild with "
        f"{home_command()} prepare <recording> --out <new-bundle>."
    )
    if isinstance(error, CursorError):
        return "Omit --cursor to restart, or reuse next_cursor with the same window and filters."
    if isinstance(error, AsrError):
        return error.guidance
    if isinstance(error, ToolError):
        return error.guidance
    if isinstance(error, BundleError):
        return bundle_guidance
    if isinstance(error, CropError):
        return "Reduce --crop to fit the source resolution, or omit it to extract the full frame."
    if args.command == "prepare":
        return (
            "Supply a readable local video and a writable --out directory outside the source file."
        )
    if isinstance(error, PermissionError):
        return "Use a readable bundle and ensure its extracts directory is writable."
    return bundle_guidance


def run_setup(args) -> int:
    from .hooks import capture_session, install

    try:
        if args.action == "capture":
            output({"captured": capture_session(Path.cwd())})
        else:
            result = install(Path.cwd(), args.agent)
            result["help"] = [f"Preview the session context with {home_command()}."]
            if args.agent == "codex":
                result["help"].append("Review and trust the installed hooks with Codex /hooks.")
            output(result)
        return 0
    except (OSError, ValueError) as error:
        output(
            {
                "error": str(error),
                "help": "Repair the hook settings or run from another writable project.",
            }
        )
        return 1


def main() -> int:
    argv = sys.argv[1:]
    if argv in (["-v"], ["-V"], ["--version"]):
        print(__version__)
        return 0
    cli = parser()
    args = cli.parse_args(argv)
    if args.command is None:
        try:
            output(home(cli, all_bundles=args.all))
        except OSError as error:
            output({"error": str(error), "help": "Run from a readable working directory."})
            return 1
        return 0

    if args.command == "setup":
        return run_setup(args)

    if (
        args.command in {"inspect", "contact-sheet"}
        and args.begin is not None
        and args.end is not None
        and args.end < args.begin
    ):
        output(
            {
                "error": "--to must be equal to or later than --from.",
                "help": f"Set --to to {args.begin} or a later time.",
            }
        )
        return 2

    import av

    from .media import EvidenceError

    mask = os.umask(0o077)
    try:
        run_media_command(args)
    except BrokenPipeError:
        return 1
    except (EvidenceError, OSError, ValueError, KeyError, av.FFmpegError) as error:
        output({"error": str(error), "help": recovery(args, error)})
        return 1
    finally:
        os.umask(mask)
    return 0


if __name__ == "__main__":
    sys.exit(main())
