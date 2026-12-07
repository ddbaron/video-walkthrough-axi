"""Install project-scoped session integrations and record evidence counts."""

import json
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

PROGRAM = "video-walkthrough-axi"
MARKER = f"# Managed by {PROGRAM} setup hooks"
SNAPSHOT = ".video-walkthrough-axi-session.json"
AGENTS = {
    "claude": ".claude/settings.local.json",
    "codex": ".codex/hooks.json",
    "opencode": ".opencode/plugins/video-walkthrough-axi.js",
    "opencode-v1": ".opencode/plugins/video-walkthrough-axi.js",
}


def is_bundle(path: Path) -> bool:
    manifest = path / "manifest.json"
    if path.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        return False
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        return (
            isinstance(data, dict)
            and data.get("schema_version") in (1, 2)
            and "artifacts" in data
            and "source" in data
        )
    except (OSError, ValueError):
        return False


def bundle_directories(root: Path) -> list[Path]:
    return sorted(path for path in (root, *root.iterdir()) if is_bundle(path))


def atomic_write(path: Path, text: str) -> None:
    with tempfile.TemporaryDirectory(prefix=".vwa-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("x", encoding="utf-8") as stream:
            temporary.chmod(0o600)
            stream.write(text)
        temporary.replace(path)


def capture_session(root: Path) -> dict:
    bundles = bundle_directories(root)
    counts = {
        "bundles": len(bundles),
        "drafts": sum(
            1 for bundle in bundles for path in bundle.glob("walkthrough-*.md") if path.is_file()
        ),
    }
    atomic_write(root / SNAPSHOT, json.dumps(counts) + "\n")
    return counts


def last_session(root: Path) -> dict:
    try:
        data = json.loads((root / SNAPSHOT).read_text(encoding="utf-8"))
        if isinstance(data, dict) and all(
            type(data.get(key)) is int for key in ("bundles", "drafts")
        ):
            return {"bundles": data["bundles"], "drafts": data["drafts"]}
    except (OSError, ValueError):
        pass
    return {}


def executable_args() -> list[str]:
    invoked = Path(sys.argv[0]).absolute()
    if invoked.name != PROGRAM:
        return [sys.executable, "-m", "video_walkthrough_axi.cli"]
    found = shutil.which(PROGRAM)
    if found and Path(found).resolve() == invoked.resolve():
        return [PROGRAM]
    return [str(invoked)]


def update_json_hooks(original: str, executable: list[str]) -> str:
    settings = json.loads(original) if original else {}
    if not isinstance(settings, dict) or not isinstance(settings.setdefault("hooks", {}), dict):
        raise ValueError("Expected a JSON object for hook settings.")
    for event, args in (("SessionStart", []), ("SessionEnd", ["setup", "capture"])):
        groups = settings["hooks"].setdefault(event, [])
        if not isinstance(groups, list):
            raise ValueError(f"Expected a list of {event} hook groups.")
        command = f"{shlex.join(executable + args)} {MARKER}"
        handler = {"type": "command", "command": command, "timeout": 3}
        for group in groups:
            if not isinstance(group, dict) or not isinstance(group.get("hooks"), list):
                raise ValueError(f"Expected a list of handlers in each {event} hook group.")
            for hook in group["hooks"]:
                if not isinstance(hook, dict):
                    raise ValueError(f"Expected a JSON object for each {event} handler.")
                if str(hook.get("command", "")).endswith(MARKER):
                    hook.update(handler)
                    break
            else:
                continue
            break
        else:
            groups.append({"hooks": [handler]})
    if original and settings == json.loads(original):
        return original
    return json.dumps(settings, ensure_ascii=False, indent=2) + "\n"


def opencode_plugin(executable: list[str], *, legacy: bool) -> str:
    runner = """
import { spawnSync } from "node:child_process"
const [bin, ...args] = EXECUTABLE
function run(directory, ...flags) {
  const result = spawnSync(bin, [...args, ...flags], {
    cwd: directory, encoding: "utf8", timeout: 2000,
  })
  return result.status === 0 ? result.stdout.trim() : ""
}
""".replace("EXECUTABLE", json.dumps(executable))
    if legacy:
        body = """
export const VideoWalkthrough = async ({ directory }) => ({
  "experimental.chat.system.transform": async (_input, output) => {
    const context = run(directory)
    if (context) output.system.push(context)
  },
  event: async ({ event }) => {
    if (event.type === "session.idle") run(directory, "setup", "capture")
  },
})
"""
    else:
        body = """
import { Plugin } from "@opencode/plugin"
export default Plugin.define({
  id: "video-walkthrough-axi",
  async setup(ctx) {
    const { directory } = ctx.location
    await ctx.session.hook("context", (event) => {
      const context = run(directory)
      if (context) event.system.push({ type: "text", text: context })
    })
    const controller = new AbortController()
    void (async () => {
      const events = ctx.event.subscribe({ types: ["session.idle"], signal: controller.signal })
      for await (const event of events) {
        if (event.type === "session.idle") run(directory, "setup", "capture")
      }
    })().catch(() => {})
    return () => controller.abort()
  },
})
"""
    return f"// {MARKER[2:]}\n{runner}{body}"


def install(root: Path, agent: str) -> dict:
    relative = AGENTS[agent]
    path = root / relative
    if path.resolve() != path:
        raise ValueError(f"Refusing to update a symlinked hook path: {relative}")
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    executable = executable_args()
    if agent.startswith("opencode"):
        if path.exists() and not original.startswith(f"// {MARKER[2:]}\n"):
            raise ValueError(f"An unmanaged plugin already exists at {relative}.")
        updated = opencode_plugin(executable, legacy=agent == "opencode-v1")
    else:
        updated = update_json_hooks(original, executable)
    changed = updated != original
    if changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, updated)
    return {"agent": agent, "path": relative, "changed": changed}
