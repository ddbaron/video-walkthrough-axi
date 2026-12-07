import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from cli_helpers import cli, toon

from video_walkthrough_axi import bundle as bundles
from video_walkthrough_axi.hooks import AGENTS, MARKER, SNAPSHOT, install

NODE = shutil.which("node")


def test_home_and_walkthrough(demo, tmp_path):
    _, bundle = demo
    empty = toon(cwd=tmp_path)
    assert empty["total"] == 0
    assert " prepare " in empty["help"][0]
    home = toon(cwd=bundle.parent)
    assert bundle.name in home["bundles"]
    assert " overview " in home["help"][0]
    assert toon(cwd=bundle)["bundles"] == ["."]

    markdown = cli("walkthrough", bundle)
    assert markdown.startswith("# Draft walkthrough")
    assert cli("walkthrough", bundle) == markdown
    assert not (bundle / "walkthrough.md").exists()


def test_full_previews_and_pagination(demo, tmp_path, monkeypatch):
    source, _ = demo
    bundle = tmp_path / "bundle with spaces"
    long_text = "É" * 601
    segments = [
        {"start": start, "end": start + 0.5, "text": long_text, "words": [], "flags": []}
        for start in (1, 2)
    ]
    monkeypatch.setattr(
        bundles, "transcribe", lambda *_: {"language": "en", "segments": segments, "flags": []}
    )
    bundles.prepare(source, bundle, None)

    args = ("inspect", bundle, "--from", 0, "--to", 3, "--kind", "speech", "--limit", 1)
    page = toon(*args)
    assert page["total"] == 2 and page["returned"] == 1
    assert page["events"][0]["speech"].endswith("(truncated, 601 chars total)")
    marker = toon(*args, "--fields", "speech_truncated")
    assert marker["events"] == [{"speech_truncated": True}]
    assert any("--full" in hint for hint in marker["help"])
    next_args = shlex.split(page["help"][0])[1:]
    full_args = shlex.split(page["help"][1])[1:]
    next_page = toon(*next_args)
    assert next_page["total"] == 2 and next_page["next_cursor"] is None
    full = toon(*full_args, "--fields", "speech")
    assert full["events"] == [{"speech": long_text}]
    assert not any("--full" in hint and "--cursor" not in hint for hint in full["help"])
    overview = toon("overview", bundle, "--fields", "speech")
    assert overview["speech"][0]["text"] == page["events"][0]["speech"]
    assert toon(*shlex.split(overview["help"][0])[1:])["speech"][0]["text"] == long_text


def test_error_guidance(demo, tmp_path):
    source, bundle = demo
    error = toon("inspect", "bundle", "--from", 0, "--to", 1, "--unexpected", code=2)
    assert "--unexpected" in error["error"]
    assert "--fields" in error["help"] and "--full" in error["help"]
    invalid = toon("overview", "bundle", "--fields", "unexpected", code=2)
    assert "choose from media" in invalid["error"]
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
    assert "no --model" in conflict["help"]

    crop = toon("frame", bundle, "--at", 0, "--crop", "0,0,100000,10", code=1)
    assert "--crop" in crop["help"] and "Reduce" in crop["help"]


def test_help_and_versions_do_not_load_media():
    code = """
import sys
from video_walkthrough_axi.cli import main
sys.modules.update({module: None for module in ('av', 'numpy', 'PIL', 'toon_format')})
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

async function* idles(signal) {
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
  const ctx = {
    location: { directory: process.cwd() },
    session: { hook: async (name, handler) => { hooks[name] = handler } },
    event: { subscribe: ({ signal }) => idles(signal) },
  }
  const dispose = await spec.setup(ctx)
  const first = { system: [] }
  await hooks.context(first)
  const second = { system: [] }
  await hooks.context(second)
  await waitForCapture()
  dispose()
  console.log(JSON.stringify({ first: first.system, second: second.system }))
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
        "    print('HOME-VIEW')\n"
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
    assert [call for call in calls if call != ["setup", "capture"]] == [[]] * (
        2 if agent == "opencode-v1" else 1
    )
    assert ["setup", "capture"] in calls
    home = ["HOME-VIEW"] if agent == "opencode-v1" else [{"type": "text", "text": "HOME-VIEW"}]
    assert observed["first"] == home and observed["second"] == home
    if agent == "opencode-v1":
        assert observed["third"] == home
