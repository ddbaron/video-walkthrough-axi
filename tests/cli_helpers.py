import json
import subprocess
import sys

import toon_format


def cli(*args, code=0, cwd=None):
    result = subprocess.run(
        [sys.executable, "-m", "video_walkthrough_axi.cli", *map(str, args)],
        capture_output=True,
        text=True,
        cwd=cwd,
    )
    assert result.returncode == code, result.stdout + result.stderr
    return result.stdout


def toon(*args, code=0, cwd=None):
    return toon_format.decode(cli(*args, code=code, cwd=cwd))


def draft(bundle, *args):
    result = toon("walkthrough", bundle, *args)
    return (bundle / result["path"]).read_text(encoding="utf-8")


def manifest_of(bundle):
    return json.loads((bundle / "manifest.json").read_text())


def frames_of(bundle):
    manifest = manifest_of(bundle)
    timeline = json.loads((bundle / manifest["artifacts"]["timeline"]["path"]).read_text())
    return [event for event in timeline if event["kind"] == "frame"]
