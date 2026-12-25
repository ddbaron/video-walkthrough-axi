import json
import os
import shlex
import subprocess
import sys

import toon_format

ASR_ENV_VARS = ("VIDEO_WALKTHROUGH_ASR_URL", "VIDEO_WALKTHROUGH_ASR_MODEL")


def clean_env(**overrides):
    env = {key: value for key, value in os.environ.items() if key not in ASR_ENV_VARS}
    env.update(overrides)
    return env


def cli(*args, code=0, cwd=None, env=None):
    result = subprocess.run(
        [sys.executable, "-m", "video_walkthrough_axi.cli", *map(str, args)],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=clean_env() if env is None else env,
    )
    assert result.returncode == code, result.stdout + result.stderr
    return result.stdout


def toon(*args, code=0, cwd=None, env=None):
    return toon_format.decode(cli(*args, code=code, cwd=cwd, env=env))


def draft(bundle, *args):
    return cli("walkthrough", bundle, *args)


def hint_args(hint, command):
    args = shlex.split(hint)
    return args[args.index(command) :]


def manifest_of(bundle):
    return json.loads((bundle / "manifest.json").read_text())


def frames_of(bundle):
    manifest = manifest_of(bundle)
    timeline = json.loads((bundle / manifest["artifacts"]["timeline"]["path"]).read_text())
    return [event for event in timeline if event["kind"] == "frame"]
