import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import toon_format
from cli_helpers import cli, hint_args, toon

from video_walkthrough_axi import bundle as bundles
from video_walkthrough_axi.hooks import AGENTS, MARKER, PROGRAM, SNAPSHOT, install

NODE = shutil.which("node")


def add_audio(source, destination):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(source),
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=1.5",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "pcm_s16le",
            str(destination),
        ],
        check=True,
    )


def test_home_and_walkthrough(demo, tmp_path):
    _, bundle = demo
    empty = toon(cwd=tmp_path)
    assert empty["total"] == 0
    assert " prepare " in empty["help"][0]
    home = toon(cwd=bundle.parent)
    assert bundle.name in home["bundles"]
    assert " overview " in home["help"][0]
    assert toon(cwd=bundle)["bundles"] == ["."]
    invocation = shlex.split(home["bin"])
    invocation[0] = str(Path(invocation[0]).expanduser())
    assert Path(invocation[0]).is_absolute()
    version = subprocess.run([*invocation, "--version"], capture_output=True, text=True)
    assert version.returncode == 0 and version.stdout.strip()

    markdown = cli("walkthrough", bundle)
    assert markdown.startswith("# Draft walkthrough")
    assert cli("walkthrough", bundle) == markdown
    assert not list(bundle.rglob("*.md"))


def test_home_bin_console_script(tmp_path):
    script = Path(sys.executable).with_name(PROGRAM)
    if not script.is_file():
        pytest.skip("the console script is not installed")
    result = subprocess.run(
        [PROGRAM],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": str(script.parent)},
    )
    assert result.returncode == 0, result.stderr
    home = toon_format.decode(result.stdout)
    invocation = shlex.split(home["bin"])
    assert invocation[1:] == []
    resolved = Path(invocation[0]).expanduser()
    assert resolved == script
    version = subprocess.run([str(resolved), "--version"], capture_output=True, text=True)
    assert version.returncode == 0 and version.stdout.strip()


def test_home_reveals_all_bundles(tmp_path):
    for index in range(12):
        bundle = tmp_path / f"bundle-{index:02d}"
        bundle.mkdir()
        (bundle / "manifest.json").write_text(
            json.dumps({"schema_version": 2, "artifacts": {}, "source": {}})
        )
    home = toon(cwd=tmp_path)
    assert home["total"] == 12
    assert len(home["bundles"]) == 10
    reveal = next(hint for hint in home["help"] if "--all" in hint)
    result = subprocess.run(["/bin/sh", "-c", reveal], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    revealed = toon_format.decode(result.stdout)
    assert revealed["total"] == 12
    assert len(revealed["bundles"]) == 12
    assert toon("--all", cwd=tmp_path)["bundles"] == revealed["bundles"]


def test_suggested_commands_use_running_invocation(demo, tmp_path):
    _, bundle = demo
    decoy_dir = tmp_path / "decoy"
    decoy_dir.mkdir()
    decoy = decoy_dir / PROGRAM
    decoy.write_text("#!/bin/sh\nexit 9\n")
    decoy.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{decoy_dir}{os.pathsep}{os.environ.get('PATH', '')}",
    }
    home = toon(cwd=bundle.parent, env=environment)
    hint = home["help"][0]
    result = subprocess.run(
        ["/bin/sh", "-c", hint], cwd=bundle.parent, capture_output=True, text=True, env=environment
    )
    assert result.returncode == 0, result.stderr
    overview = toon_format.decode(result.stdout)
    assert overview["media"]
    assert overview["counts"]["frames"] > 0


def test_home_bin_keeps_relative_invocation(tmp_path):
    script = Path(sys.executable).with_name(PROGRAM)
    if not script.is_file():
        pytest.skip("the console script is not installed")
    runner = tmp_path / "runner"
    runner.mkdir()
    running = runner / PROGRAM
    running.write_bytes(script.read_bytes())
    running.chmod(0o755)
    decoy_dir = tmp_path / "decoy"
    decoy_dir.mkdir()
    decoy = decoy_dir / PROGRAM
    decoy.write_text("#!/bin/sh\nexit 9\n")
    decoy.chmod(0o755)
    for index in range(12):
        bundle = runner / f"bundle-{index:02d}"
        bundle.mkdir()
        (bundle / "manifest.json").write_text(
            json.dumps({"schema_version": 2, "artifacts": {}, "source": {}})
        )
    environment = {**os.environ, "PATH": f"{decoy_dir}{os.pathsep}{script.parent}"}
    result = subprocess.run(
        [f"./{PROGRAM}"], cwd=runner, capture_output=True, text=True, env=environment
    )
    assert result.returncode == 0, result.stderr
    home = toon_format.decode(result.stdout)
    assert shlex.split(home["bin"]) == [str(running)]
    reveal = next(hint for hint in home["help"] if "--all" in hint)
    assert shlex.split(reveal)[0] == str(running)
    revealed = subprocess.run(
        ["/bin/sh", "-c", reveal], cwd=runner, capture_output=True, text=True, env=environment
    )
    assert revealed.returncode == 0, revealed.stderr
    assert toon_format.decode(revealed.stdout)["total"] == 12


def test_home_bin_quotes_path_with_spaces(tmp_path):
    script = Path(sys.executable).with_name(PROGRAM)
    if not script.is_file():
        pytest.skip("the console script is not installed")
    home_dir = tmp_path / "home dir"
    bin_dir = home_dir / "my apps"
    bin_dir.mkdir(parents=True)
    copied = bin_dir / PROGRAM
    copied.write_bytes(script.read_bytes())
    copied.chmod(0o755)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for index in range(12):
        bundle = workspace / f"bundle-{index:02d}"
        bundle.mkdir()
        (bundle / "manifest.json").write_text(
            json.dumps({"schema_version": 2, "artifacts": {}, "source": {}})
        )
    environment = {**os.environ, "HOME": str(home_dir), "PATH": str(bin_dir)}
    result = subprocess.run(
        [PROGRAM], cwd=workspace, capture_output=True, text=True, env=environment
    )
    assert result.returncode == 0, result.stderr
    home = toon_format.decode(result.stdout)
    assert home["bin"].startswith("~/")
    assert shlex.split(home["bin"]) == [f"~/{copied.relative_to(home_dir)}"]
    reveal = next(hint for hint in home["help"] if "--all" in hint)
    result = subprocess.run(
        ["/bin/sh", "-c", reveal], cwd=workspace, capture_output=True, text=True, env=environment
    )
    assert result.returncode == 0, result.stderr
    revealed = toon_format.decode(result.stdout)
    assert revealed["total"] == 12
    assert len(revealed["bundles"]) == 12


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_home_skips_unreadable_children(tmp_path):
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    hidden.chmod(0)
    try:
        home = toon(cwd=tmp_path)
        assert home["total"] == 0 and home["bundles"] == []
        assert toon("setup", "capture", cwd=tmp_path) == {"captured": {"bundles": 0}}
    finally:
        hidden.chmod(0o700)


def test_full_previews_and_pagination(demo, tmp_path, monkeypatch):
    source, _ = demo
    bundle = tmp_path / "bundle with spaces"
    first_text = "É" * 500 + "TAIL-ONE"
    second_text = "É" * 500 + "TAIL-TWO"
    segments = [
        {"start": start, "end": start + 0.5, "text": text, "words": [], "flags": []}
        for start, text in ((1, first_text), (2, second_text))
    ]
    monkeypatch.setattr(
        bundles, "transcribe", lambda *_: {"language": "en", "segments": segments, "flags": []}
    )
    bundles.prepare(source, bundle, None)

    args = ("inspect", bundle, "--from", 0, "--to", 3, "--kind", "speech", "--limit", 1)
    page = toon(*args)
    assert page["total"] == 2 and page["returned"] == 1
    preview = page["events"][0]["speech"]
    assert "TAIL-ONE" not in preview
    assert preview.startswith(first_text[:500])
    assert preview.endswith("(truncated, 508 chars total)")
    marker = toon(*args, "--fields", "speech_truncated", "--cursor", page["next_cursor"])
    assert marker["events"] == [{"speech_truncated": True}]
    hint = next(hint for hint in marker["help"] if "--full" in hint)
    hint_command = hint_args(hint, "inspect")
    assert hint_command[hint_command.index("--cursor") + 1] == page["next_cursor"]
    assert toon(*hint_command)["events"] == [{"speech_truncated": False, "speech": second_text}]
    next_args = hint_args(page["help"][0], "inspect")
    full_args = hint_args(page["help"][1], "inspect")
    next_page = toon(*next_args)
    assert next_page["total"] == 2 and next_page["next_cursor"] is None
    full = toon(*full_args, "--fields", "speech")
    assert full["events"] == [{"speech": first_text}]
    assert not any("--full" in hint and "--cursor" not in hint for hint in full["help"])
    overview = toon("overview", bundle, "--fields", "speech")
    assert overview["speech"][0]["text"] == page["events"][0]["speech"]
    assert toon(*hint_args(overview["help"][0], "overview"))["speech"][0]["text"] == first_text


def test_ocr_truncation_hint(demo, tmp_path, monkeypatch):
    source, _ = demo
    bundle = tmp_path / "ocr preview"
    long_text = "W" * 500 + "TAIL-MARKER"
    settings = {
        "asr": None,
        "ocr": {"page_segmentation": 11, "language": "eng"},
        "ocr_request": "auto",
    }
    backends = {
        "asr": None,
        "ocr": {"name": "tesseract", "version": "test", "language_sha256": "0"},
    }
    monkeypatch.setattr(bundles, "backend_config", lambda *_, **__: (settings, backends, {}))
    monkeypatch.setattr(
        bundles,
        "screen_text",
        lambda paths, _: [{"text": long_text, "words": [], "flags": []} for _ in paths],
    )
    bundles.prepare(source, bundle, None, "auto")

    base = ("inspect", bundle, "--from", 0, "--to", 20, "--limit", 100)
    without_ocr = toon(*base, "--fields", "kind,ocr")
    assert without_ocr["events"] and all(event["ocr"] is None for event in without_ocr["events"])

    args = (*base, "--ocr", "on")
    preview = toon(*args, "--fields", "kind,ocr")
    assert preview["events"]
    assert all("TAIL-MARKER" not in event["ocr"] for event in preview["events"])
    assert all(event["ocr"].startswith(long_text[:500]) for event in preview["events"])
    assert all(event["ocr"].endswith("(truncated, 511 chars total)") for event in preview["events"])
    marker = toon(*args, "--fields", "kind,ocr_truncated")
    frames = [event for event in marker["events"] if event["kind"] == "frame"]
    assert frames and all(event["ocr_truncated"] is True for event in frames)
    hint = next(hint for hint in marker["help"] if "--full" in hint)
    expanded = toon(*hint_args(hint, "inspect"))
    assert all(event["ocr"] == long_text for event in expanded["events"])
    assert all(event["ocr_truncated"] is False for event in expanded["events"])


def test_error_guidance(demo, tmp_path):
    source, bundle = demo
    error = toon("inspect", "bundle", "--from", 0, "--to", 1, "--unexpected", code=2)
    assert "--unexpected" in error["error"]
    assert "--fields" in error["help"] and "--full" in error["help"]
    invalid = toon("overview", "bundle", "--fields", "unexpected", code=2)
    assert "choose from media" in invalid["error"]
    all_alias = toon("overview", "bundle", "--fields", "all", code=2)
    assert "unknown fields all" in all_alias["error"]
    missing = toon("overview", tmp_path / "missing", code=1)
    assert "prepare <recording>" in missing["help"]
    assert "--agent" in toon("setup", "hooks", "--agent", "codex", "--unknown", code=2)["help"]

    cursor_path = toon("inspect", tmp_path / "cursor-demo", "--from", 0, "--to", 1, code=1)
    assert "prepare <recording>" in cursor_path["help"]

    conflict = toon(
        "prepare",
        source,
        "--out",
        tmp_path / "conflict",
        "--model",
        tmp_path / "model",
        "--asr-url",
        "http://127.0.0.1:8080/v1",
        "--asr-model",
        "whisper",
        code=1,
    )
    assert "--model DIR alone" in conflict["help"]

    crop = toon("frame", bundle, "--at", 0, "--crop", "0,0,100000,10", code=1)
    assert "--crop" in crop["help"] and "Reduce" in crop["help"]


def test_asr_error_guidance(demo, tmp_path):
    source, _ = demo
    narrated = tmp_path / "narrated.mkv"
    add_audio(source, narrated)

    missing_model = toon("prepare", narrated, "--out", tmp_path / "no-model", code=1)
    assert "--model" in missing_model["help"] and "--asr-url" in missing_model["help"]

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    missing_weights = toon(
        "prepare", narrated, "--out", tmp_path / "no-weights", "--model", model, code=1
    )
    assert "weights.safetensors" in missing_weights["help"]

    if importlib.util.find_spec("mlx_whisper") is None:
        (model / "weights.safetensors").write_bytes(b"")
        missing_mlx = toon(
            "prepare", narrated, "--out", tmp_path / "no-mlx", "--model", model, code=1
        )
        assert "mlx" in missing_mlx["help"]

    invalid_url = toon(
        "prepare",
        narrated,
        "--out",
        tmp_path / "invalid-url",
        "--asr-url",
        "ftp://127.0.0.1/v1",
        "--asr-model",
        "whisper",
        code=1,
    )
    assert "--model DIR" in invalid_url["help"]

    offline_server = toon(
        "prepare",
        narrated,
        "--out",
        tmp_path / "offline-server",
        env={
            **os.environ,
            "VIDEO_WALKTHROUGH_ASR_URL": "http://127.0.0.1:1/v1",
            "VIDEO_WALKTHROUGH_ASR_MODEL": "whisper",
        },
        code=1,
    )
    assert "Remote ASR request failed" in offline_server["error"]
    assert "running" in offline_server["help"]
    assert "--model DIR" in offline_server["help"]

    public_host = toon(
        "prepare",
        narrated,
        "--out",
        tmp_path / "public-host",
        "--asr-url",
        "http://8.8.8.8/v1",
        "--asr-model",
        "whisper",
        code=1,
    )
    assert "loopback" in public_host["help"]


def test_prepare_failure_guidance(demo, tmp_path):
    source, _ = demo
    missing_tools = toon(
        "prepare",
        source,
        "--out",
        tmp_path / "no-tools",
        code=1,
        env={**os.environ, "PATH": ""},
    )
    assert "PATH" in missing_tools["help"]
    assert "writable --out" not in missing_tools["help"]

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{")
    corrupt = toon("prepare", source, "--out", broken, code=1)
    assert "rebuild" in corrupt["help"]
    assert "writable --out" not in corrupt["help"]

    schema = tmp_path / "schema"
    schema.mkdir()
    (schema / "manifest.json").write_text('{"schema_version": 99}')
    old_schema = toon("prepare", source, "--out", schema, code=1)
    assert "rebuild" in old_schema["help"]

    inside = tmp_path / "inside"
    inside.mkdir()
    nested_temp = toon(
        "prepare",
        source,
        "--out",
        inside,
        code=1,
        env={**os.environ, "TMPDIR": str(inside)},
    )
    assert "rebuild" in nested_temp["help"]


def test_help_and_versions_do_not_load_media():
    code = """
import sys
sys.modules.update({module: None for module in ('av', 'numpy', 'PIL', 'toon_format')})
from video_walkthrough_axi.cli import main
sys.argv = ['video-walkthrough-axi', *sys.argv[1:]]
raise SystemExit(main())
"""
    for args in (("-v",), ("-V",), ("--version",), ("--help",), ("inspect", "--help")):
        result = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_project_session_hooks(agent, tmp_path, monkeypatch):
    config = tmp_path / AGENTS[agent]
    config.parent.mkdir()
    unrelated = {"hooks": [{"type": "command", "command": "echo other hook"}]}
    config.write_text(json.dumps({"hooks": {"SessionStart": [unrelated]}}))
    original = toon("setup", "hooks", "--agent", agent, cwd=tmp_path)
    assert original["changed"]
    settings = json.loads(config.read_text())
    assert settings["hooks"]["SessionStart"][0] == unrelated
    mtime = config.stat().st_mtime_ns
    assert not toon("setup", "hooks", "--agent", agent, cwd=tmp_path)["changed"]
    assert config.stat().st_mtime_ns == mtime

    for event in ("SessionEnd", "SessionStart"):
        handler = settings["hooks"][event][-1]["hooks"][0]
        argv = shlex.split(handler["command"], comments=True)
        result = subprocess.run(argv, cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        if event == "SessionStart":
            assert "last_session:" in result.stdout
    assert json.loads((tmp_path / SNAPSHOT).read_text()) == {"bundles": 0}

    monkeypatch.setattr("video_walkthrough_axi.hooks.executable_args", lambda: ["/new path/vwa"])
    assert install(tmp_path, agent)["changed"]
    assert not install(tmp_path, agent)["changed"]
    repaired = json.loads(config.read_text())["hooks"]["SessionStart"]
    assert len(repaired) == 2
    assert repaired[1]["hooks"][0]["command"] == f"'/new path/vwa' {MARKER}"


@pytest.mark.parametrize("agent", ["opencode", "opencode-v1"])
def test_opencode_install(agent, tmp_path):
    result = toon("setup", "hooks", "--agent", agent, cwd=tmp_path)
    path = tmp_path / result["path"]
    assert not toon("setup", "hooks", "--agent", agent, cwd=tmp_path)["changed"]
    path.write_text("// unrelated")
    assert (
        "unmanaged plugin"
        in toon("setup", "hooks", "--agent", agent, cwd=tmp_path, code=1)["error"]
    )
    assert path.read_text() == "// unrelated"
    assert "Examples:" in cli("setup", "hooks", "--help")


OPENCODE_PLUGIN_HARNESS = """
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { pathToFileURL } from "node:url"

const [pluginPath, mode, logPath] = process.argv.slice(2)

async function* idles(start, signal) {
  await start
  yield { type: "session.idle" }
  if (!signal.aborted) {
    await new Promise((resolve) => signal.addEventListener("abort", resolve, { once: true }))
  }
}

const calls = () =>
  readFileSync(logPath, "utf8")
    .split("\\n")
    .filter(Boolean)
    .map((line) => JSON.parse(line))

const captures = () => calls().filter((args) => args.join(" ") === "setup capture").length

async function waitForCapture() {
  for (let attempt = 0; attempt < 300 && captures() !== 1; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 10))
  }
  assert.equal(captures(), 1, "session idle did not capture")
}

if (mode === "opencode-v1") {
  const { VideoWalkthrough } = await import(pathToFileURL(pluginPath))
  const plugin = await VideoWalkthrough({ directory: process.cwd() })
  const first = { system: [] }
  await plugin["experimental.chat.system.transform"]({}, first)
  const second = { system: [] }
  await plugin["experimental.chat.system.transform"]({}, second)
  await plugin.event({ event: { type: "session.idle" } })
  assert.equal(captures(), 1, "session idle did not capture")
  const third = { system: [] }
  await plugin["experimental.chat.system.transform"]({}, third)
  console.log(JSON.stringify({ first: first.system, second: second.system, third: third.system }))
} else {
  const { default: spec } = await import(pathToFileURL(pluginPath))
  const hooks = {}
  let release
  const start = new Promise((resolve) => { release = resolve })
  const ctx = {
    location: { directory: process.cwd() },
    session: { hook: async (name, handler) => { hooks[name] = handler } },
    event: { subscribe: ({ signal }) => idles(start, signal) },
  }
  const dispose = await spec.setup(ctx)
  const first = { system: [] }
  await hooks.context(first)
  const second = { system: [] }
  await hooks.context(second)
  release()
  await waitForCapture()
  const third = { system: [] }
  await hooks.context(third)
  dispose()
  console.log(JSON.stringify({ first: first.system, second: second.system, third: third.system }))
}
"""


@pytest.mark.skipif(NODE is None, reason="the generated OpenCode plugin runs under node")
@pytest.mark.parametrize("agent", ["opencode", "opencode-v1"])
def test_opencode_plugin_session_lifecycle(agent, tmp_path, monkeypatch):
    log = tmp_path / "calls.jsonl"
    fake = tmp_path / "fake_cli.py"
    fake.write_text(
        "import json, sys\n"
        f"LOG = {json.dumps(str(log))}\n"
        "with open(LOG, 'a', encoding='utf-8') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1:] != ['setup', 'capture']:\n"
        "    seen = [line for line in open(LOG, encoding='utf-8') if 'capture' not in line]\n"
        "    print('HOME-VIEW', len(seen))\n"
    )
    monkeypatch.setattr(
        "video_walkthrough_axi.hooks.executable_args", lambda: [sys.executable, str(fake)]
    )
    monkeypatch.chdir(tmp_path)
    plugin = tmp_path / install(Path.cwd(), agent)["path"]
    (tmp_path / "package.json").write_text(json.dumps({"type": "module"}))
    stub = tmp_path / "node_modules" / "@opencode" / "plugin"
    stub.mkdir(parents=True)
    (stub / "package.json").write_text(
        json.dumps({"name": "@opencode/plugin", "type": "module", "main": "index.js"})
    )
    (stub / "index.js").write_text("export const Plugin = { define: (spec) => spec }\n")
    harness = tmp_path / "harness.mjs"
    harness.write_text(OPENCODE_PLUGIN_HARNESS)

    result = subprocess.run(
        [NODE, str(harness), str(plugin), agent, str(log)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    observed = json.loads(result.stdout)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls == [[], ["setup", "capture"], []]

    def entry(text):
        return [text] if agent == "opencode-v1" else [{"type": "text", "text": text}]

    assert observed["first"] == entry("HOME-VIEW 1")
    assert observed["second"] == entry("HOME-VIEW 1")
    assert observed["third"] == entry("HOME-VIEW 2")
