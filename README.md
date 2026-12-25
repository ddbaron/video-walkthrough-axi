# video-walkthrough-axi

[![PyPI](https://img.shields.io/pypi/v/video-walkthrough-axi)](https://pypi.org/project/video-walkthrough-axi/)

Turn a software recording into a timestamped transcript, native screenshots, a merged timeline, and a draft UX walkthrough. The [agent skill](skills/video-walkthrough/SKILL.md) guides any harness through reviewing that evidence and writing a finished workflow.

## Install

Use Python 3.11 or later on macOS or Linux. Install FFmpeg and FFprobe and put them on `PATH`. For local offline transcription of recordings with audio, use Apple Silicon and install the `mlx` extra. You can also opt in to a private OpenAI-compatible HTTP speech-to-text service on macOS or Linux without installing `mlx`. Tesseract with English language data is optional.

Install from [PyPI](https://pypi.org/project/video-walkthrough-axi/):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'video-walkthrough-axi[mlx]'
```

Or, after creating and activating the virtual environment, install from a git checkout:

```sh
git clone https://github.com/ddbaron/video-walkthrough-axi.git
cd video-walkthrough-axi
python -m pip install '.[mlx]'
```

Use `python -m pip install 'video-walkthrough-axi'` to prepare video-only recordings, use remote ASR, or read existing bundles without MLX (or `python -m pip install .` in a checkout). On macOS, Homebrew installs the media tools with `brew install ffmpeg tesseract`.

For one-off commands without an executable on `PATH`, run the v0.1.6 release with `uvx` or `pipx run`:

```sh
uvx --from 'video-walkthrough-axi[mlx]==0.1.6' video-walkthrough-axi --help
pipx run --spec 'video-walkthrough-axi[mlx]==0.1.6' video-walkthrough-axi --help
```

For local audio transcription with `uvx`, use `uvx --from 'video-walkthrough-axi[mlx]==0.1.6' video-walkthrough-axi` followed by the command arguments. The session integration installs hooks that run the executable later, so install it first as described in [Agent session integration](#agent-session-integration).

For local transcription, download a local MLX Whisper model once. The following example uses a quantized large-v3-turbo model.

```sh
hf download mlx-community/whisper-large-v3-turbo-q4 config.json weights.npz \
  --local-dir "$HOME/.local/share/video-walkthrough-axi/whisper"
```

`hf` is installed with the `mlx` extra. An existing MLX Whisper directory with a `config.json` and `weights.safetensors` or `weights.npz` also works. Pass its local path with `--model DIR`.

To make a private OpenAI-compatible speech-to-text endpoint such as aijudit the default, set both environment variables in your shell startup file or the environment that launches the tool. Replace the example URL and model with those for your server.

```sh
export VIDEO_WALKTHROUGH_ASR_URL=http://127.0.0.1:8080/v1
export VIDEO_WALKTHROUGH_ASR_MODEL=tdt-0.6b-v3-f16
video-walkthrough-axi prepare ./recording.mp4 --out ./bundle
```

`--asr-url URL` and `--asr-model NAME` override their corresponding environment values for one run. Remote ASR requires both values. Use `--model DIR` by itself to select local MLX Whisper and ignore the environment defaults. Videos without an audio stream skip transcription.

## Commands

```sh
bundle="./bundle"
video-walkthrough-axi prepare ./recording.mp4 --out "$bundle" \
  --model "$HOME/.local/share/video-walkthrough-axi/whisper"
video-walkthrough-axi overview "$bundle"
video-walkthrough-axi inspect "$bundle" --from 00:10 --to 00:25 --kind frame --min-delta 0.005
video-walkthrough-axi contact-sheet "$bundle" --from 00:10 --to 00:25
video-walkthrough-axi frame "$bundle" --at 00:15.250 --crop 400,160,240,90
video-walkthrough-axi walkthrough "$bundle" > "$bundle/walkthrough.md"
```

- **`prepare FILE --out DIR`** scans decoded frames at native resolution and merges near-identical screens using a color difference threshold. It builds a private evidence bundle, detects the speech language automatically when an audio stream is present, and publishes the manifest after validating the artifacts. The output reports the selected transcription backend in `asr_backend`, with a null value for videos without audio. OCR defaults to off. Pass `--ocr auto` to run Tesseract when available. An existing bundle can reuse evidence keyed by source SHA-256, settings, and backend and model fingerprints.
- **`overview BUNDLE`** returns recording metadata, flags, counts, and speech previews. Request the frame index with `--fields frames`. Consecutive speech segments flagged for both quiet audio and low confidence appear as a single entry with a time range and a count. The linked transcript retains the original speech evidence.
- **`inspect BUNDLE --from TIME --to TIME`** returns events in recording order with the preceding screenshot, where available. Use `--kind frame` or `--kind speech` to filter events and `--min-delta FRACTION` to filter frames by the fraction of screen pixels that changed. Frame events enter the window at `change_start` and report the actual PNG timestamp as `time`. For extended-motion frames, `change_start` records when the motion began, and `time` determines window placement, screen context, and speech attribution. Follow `next_cursor` with `--cursor` and the same window and filters. The default row gives `kind`, `time`, `path`, and `speech`. The default page holds 20 events, with a maximum of 100. `total` counts all matching events before pagination. Select fields such as `--fields kind,time,path,global_delta` to see additional metadata. `--ocr on` adds stored OCR previews. Open the timeline for OCR word boxes.
- **`contact-sheet BUNDLE`** saves PNG grids of up to 20 thumbnails each under `BUNDLE/extracts/`. Labels show each screenshot’s position in the overview frame index and its actual timestamp. Use `--from TIME` and `--to TIME` to narrow the selection. Open the native screenshots to verify text and values.
- **`frame BUNDLE --at TIME`** checks the source SHA-256 and saves a native PNG under `BUNDLE/extracts/`. The result gives a bundle-relative path named for the actual timestamp, with distinct names for different crops. It includes the actual presentation timestamp, source PTS and time base, and whether the chosen frame was exact or nearest. For `--crop X,Y,W,H`, use source pixel coordinates from the upper left before any player rotation or scaling.
- **`walkthrough BUNDLE`** prints ordered Markdown steps with screenshot links and speech. Pass `--ocr on` to include stored on-screen text. Save the Markdown in the bundle directory so its relative image links resolve.

Times accept seconds, `MM:SS`, or `HH:MM:SS`, including fractional seconds. Preview text longer than 500 characters includes the original character count. Use `--full` on `inspect` or `overview` to read the complete text. TOON results include suggested commands when there are follow-up actions. Run any command with `--help` for flags and examples. Use `-v`, `-V`, or `--version` for the version. The walkthrough draft is the one deliberate Markdown output; all other results are TOON.

Run `video-walkthrough-axi` without arguments to see evidence bundles in the current directory and its immediate subdirectories. Pass `--all` to list more than the first ten.

## Agent session integration

Install the executable first. Choose one command and omit `[mlx]` if you don't need local audio transcription:

```sh
uv tool install 'video-walkthrough-axi[mlx]==0.1.6'
pipx install 'video-walkthrough-axi[mlx]==0.1.6'
```

From the directory where you start the agent and keep the evidence bundles, install hooks for your harness. The start and session-end hooks run that installed executable later, so do not run `setup hooks` or `setup capture` through `uvx` or `pipx run`.

```sh
video-walkthrough-axi setup hooks --agent claude
video-walkthrough-axi setup hooks --agent codex
video-walkthrough-axi setup hooks --agent opencode
```

Choose one command. Use `--agent opencode-v1` for OpenCode 1.x. The installer preserves unrelated hooks, updates its own entry when the executable moves, and reports an unchanged installation on repeat runs. For Codex, trust the project and review the installed hooks with `/hooks`. If you disabled hooks in Codex, enable them with `[features]` and `hooks = true`.

The start hook shows the local bundle summary. At session end (session idle in OpenCode), the integration saves just the current bundle count in `.video-walkthrough-axi-session.json`. The next summary shows that count as `last_session`. This uses local files and reads no agent transcript. To remove the integration, delete the two hook handlers ending in `# Managed by video-walkthrough-axi setup hooks` or the generated OpenCode plugin at `.opencode/plugins/video-walkthrough-axi.js`. The counts file can be deleted separately.

For on-demand guidance or a harness without hooks, install the [bundled skill](skills/video-walkthrough/SKILL.md). Either integration can be used independently.

## Bundle and privacy

Local transcription runs offline after the dependencies and model are installed. The tool loads the specified local model from disk and opens the recording with local file protocols. When a remote ASR URL and model are configured, `prepare` uploads 90-second 16 kHz mono WAV chunks to `{URL}/audio/transcriptions` using `verbose_json` word timestamps and restores each chunk's timestamp offset relative to the recording origin. `--asr-url` is restricted to loopback, private, and tailnet hosts (`127.0.0.0/8`, `::1`, RFC 1918, `fc00::/7`, and `100.64.0.0/10`) with HTTP proxies and redirects disabled. Remote ASR errors fail immediately without falling back to another backend. OCR runs locally. The original video stays at its source path.

Prepare and frame use a private directory under the system temporary directory, outside the evidence bundle, to read a copy of the recording that matches the verified hash. Allow enough space there for the copy while either command runs.

`manifest.json` is a formatted schema version 2 summary with the source path and SHA-256, stream offsets, backend and model fingerprints, settings, counts, and artifact references. Referenced generations under `evidence/` contain the native PNGs, `transcript.json`, and `timeline.json`. The transcript stores words and their timestamps. The timeline contains frame metadata and selection reasons alongside speech events, and includes OCR words, confidence scores, and pixel boxes when available. The CLI also reads existing schema version 1 bundles. Bundle times are relative to the recording origin, with that origin and the selected streams documented in the manifest.

Bundles, terminal output, crops and derived drafts may contain private material. Keep them with the recording and use a private destination when redirecting CLI output. Prior generations remain in the bundle so earlier screenshot links and cache entries remain usable.

Distinct screens can be captured even when visible for one frame. The `single-frame` flag identifies those screenshots. The detector skips small, localized cursor-sized changes and compares retained candidates against the last emitted screenshot. It condenses short fades and bursts of large visual changes to the settled endpoint, with priority for held screens and brief excursions that return to the previous state. Sustained motion remains capped at three screenshots per recording second. When sustained motion is thinned, the latest retained motion screenshot carries the `extended-motion` reason and an `unsettled-screen` flag. Its change start follows the observed motion across seconds and resets after a held screen. Speech and OCR flags mark items to review, including quiet audio and low-confidence words.

## Checks

Run these commands from the repository root. Put FFmpeg and FFprobe on `PATH` before running pytest. The [GitHub Actions workflow](.github/workflows/checks.yml) lists the CI runners and the pinned Ruff version.

```sh
python -m pip install -e '.[dev]'
python -m ruff check .
python -m pytest
python scripts/check_file_size.py
```

See the [Ruff configuration](pyproject.toml) for the complexity limit and the [size checker](scripts/check_file_size.py) for how it counts code lines in tracked Python files that are present in the working tree. The tests also run the [skill sync check](scripts/sync_skill.py), which compares the packaged skill's CLI reference with the parser; regenerate that reference with `python -m scripts.sync_skill --write` after changing commands or flags.

The tests generate a fictional software demo with a dropdown, a brief confirmation, a warning, and dollar amounts. OCR checks run when Tesseract and English language data are installed. To include the macOS `say` narration and quiet speech check, install the `mlx` extra and set `VIDEO_WALKTHROUGH_TEST_MODEL` to a local model directory before running the checks.
