"""Check the packaged skill's CLI reference, or regenerate it with --write."""

import argparse
from pathlib import Path

from video_walkthrough_axi.cli import parser

SKILL = Path(__file__).resolve().parents[1] / "skills/video-walkthrough/SKILL.md"
BEGIN = "<!-- BEGIN GENERATED CLI USAGE -->\n"
END = "<!-- END GENERATED CLI USAGE -->\n"


def usage_lines(command):
    yield " ".join(command.format_usage().removeprefix("usage:").split())
    for child in getattr(command, "command_parsers", {}).values():
        yield from usage_lines(child)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--write", action="store_true", help="regenerate the CLI reference")
    write = args.parse_args().write
    original = SKILL.read_text(encoding="utf-8")
    before, begin, rest = original.partition(BEGIN)
    _, end, after = rest.partition(END)
    if not begin or not end:
        args.exit(1, "Missing generated CLI usage markers in the packaged skill.\n")
    usage = "\n".join(usage_lines(parser()))
    expected = f"{before}{begin}\n```text\n{usage}\n```\n\n{end}{after}"
    if write:
        SKILL.write_text(expected, encoding="utf-8")
    elif original != expected:
        args.exit(
            1, "Packaged skill CLI usage is stale. Run python -m scripts.sync_skill --write.\n"
        )


if __name__ == "__main__":
    main()
