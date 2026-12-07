import json
import shlex
import subprocess
import sys

import pytest
from cli_helpers import cli, toon

from video_walkthrough_axi import bundle as bundles
from video_walkthrough_axi.hooks import AGENTS, MARKER, SNAPSHOT, install


def test_home_and_draft(demo, tmp_path):
    _, bundle = demo
    empty = toon(cwd=tmp_path)
    assert empty["total"] == 0
    assert " prepare " in empty["help"][0]
    home = toon(cwd=bundle.parent)
    assert bundle.name in home["bundles"]
    assert " overview " in home["help"][0]
    assert toon(cwd=bundle)["bundles"] == ["."]

    result = toon("walkthrough", bundle)
    path = bundle / result["path"]
    assert result["format"] == "markdown"
    assert path.read_text().startswith("# Draft walkthrough")
    assert toon("walkthrough", bundle) == result
    assert path.stat().st_mode & 0o077 == 0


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


def test_error_guidance(tmp_path):
    error = toon("inspect", "bundle", "--from", 0, "--to", 1, "--unexpected", code=2)
    assert "--unexpected" in error["error"]
    assert "--fields" in error["help"] and "--full" in error["help"]
    invalid = toon("overview", "bundle", "--fields", "unexpected", code=2)
    assert "choose from media" in invalid["error"]
    missing = toon("overview", tmp_path / "missing", code=1)
    assert "prepare <recording>" in missing["help"]
    assert "--agent" in toon("setup", "hooks", "--agent", "codex", "--unknown", code=2)["help"]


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
    assert json.loads((tmp_path / SNAPSHOT).read_text()) == {"bundles": 0, "drafts": 0}

    monkeypatch.setattr("video_walkthrough_axi.hooks.executable_args", lambda: ["/new path/vwa"])
    assert install(tmp_path, agent)["changed"]
    assert not install(tmp_path, agent)["changed"]
    repaired = json.loads(config.read_text())["hooks"]["SessionStart"]
    assert len(repaired) == 2
    assert repaired[1]["hooks"][0]["command"] == f"'/new path/vwa' {MARKER}"


@pytest.mark.parametrize(
    ("agent", "context_hook"),
    [("opencode", 'ctx.session.hook("context"'), ("opencode-v1", "chat.system.transform")],
)
def test_opencode_install(agent, context_hook, tmp_path):
    result = toon("setup", "hooks", "--agent", agent, cwd=tmp_path)
    path = tmp_path / result["path"]
    plugin = path.read_text()
    assert context_hook in plugin
    assert '"session.idle"' in plugin and '"setup", "capture"' in plugin
    assert not toon("setup", "hooks", "--agent", agent, cwd=tmp_path)["changed"]
    path.write_text("// unrelated")
    assert (
        "unmanaged plugin"
        in toon("setup", "hooks", "--agent", agent, cwd=tmp_path, code=1)["error"]
    )
    assert path.read_text() == "// unrelated"
    assert "Examples:" in cli("setup", "hooks", "--help")
