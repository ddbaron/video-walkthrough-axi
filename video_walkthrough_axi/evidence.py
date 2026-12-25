"""Collect local speech and optional screen text with uncertainty cues."""

import csv
import math
import os
import shutil
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from .media import AsrError, BundleError, EvidenceError, device_signature, digest, run
from .remote_asr import (
    REMOTE_CHUNK_SECONDS,
    REMOTE_RESPONSE_FORMAT,
    RemoteASRConfig,
    transcribe_remote,
    validate_remote_asr,
)

ASR_MODEL_GUIDANCE = (
    "Pass --model DIR with a local MLX Whisper model, or --asr-url URL with --asr-model NAME."
)
ASR_OPTION_GUIDANCE = (
    "Use --model DIR alone for local processing, or --asr-url URL with --asr-model NAME "
    "alone for remote."
)

ASR_SETTINGS = {
    "sample_rate": 16000,
    "word_timestamps": True,
    "condition_on_previous_text": False,
    "quiet_dbfs": -42.0,
    "quiet_word_min_seconds": 0.1,
    "low_logprob": -0.8,
    "no_speech_probability": 0.6,
    "low_word_probability": 0.35,
}
REMOTE_ASR_SETTINGS = {
    "sample_rate": ASR_SETTINGS["sample_rate"],
    "word_timestamps": True,
    "chunk_seconds": REMOTE_CHUNK_SECONDS,
    "response_format": REMOTE_RESPONSE_FORMAT,
    "quiet_dbfs": ASR_SETTINGS["quiet_dbfs"],
    "quiet_word_min_seconds": ASR_SETTINGS["quiet_word_min_seconds"],
    "low_word_probability": ASR_SETTINGS["low_word_probability"],
}
OCR_SETTINGS = {"page_segmentation": 11, "language": "eng"}


@dataclass(frozen=True)
class BackendInput:
    path: Path
    identity: tuple
    sha256: str


def fingerprint(path: Path, inputs: dict[str, BackendInput]) -> str:
    resolved = path.resolve(strict=True)
    identity = device_signature(resolved)[:4]
    sha256 = digest(resolved)
    inputs[path.name] = BackendInput(resolved, identity, sha256)
    return sha256


def snapshot_inputs(directory: Path, inputs: dict[str, BackendInput]) -> None:
    for name, item in inputs.items():
        snapshot = directory / name
        shutil.copyfile(item.path, snapshot)
        if digest(snapshot) != item.sha256:
            raise BundleError("Speech or OCR backend inputs changed during processing.")


def _local_asr_config(
    model: Path | None,
    inputs: dict[str, BackendInput],
) -> tuple[dict, dict]:
    if model is None or not (model / "config.json").is_file():
        raise AsrError(
            "Audio requires --model DIR or --asr-url URL with --asr-model NAME.",
            ASR_MODEL_GUIDANCE,
        )
    weights = next(
        (model / f for f in ("weights.safetensors", "weights.npz") if (model / f).is_file()),
        None,
    )
    if weights is None:
        raise AsrError(
            "The model directory needs weights.safetensors or weights.npz.",
            "Point --model at a directory containing config.json and weights.safetensors or "
            "weights.npz.",
        )
    try:
        mlx_whisper = version("mlx-whisper")
        mlx = version("mlx")
    except PackageNotFoundError as error:
        raise AsrError(
            "Install video-walkthrough-axi[mlx] on Apple Silicon.",
            "Install video-walkthrough-axi[mlx] on Apple Silicon, or drop --model and pass "
            "both --asr-url and --asr-model.",
        ) from error
    return ASR_SETTINGS, {
        "name": "mlx-whisper",
        "version": mlx_whisper,
        "mlx_version": mlx,
        "model": {
            "config_sha256": fingerprint(model / "config.json", inputs),
            "weights_file": weights.name,
            "weights_sha256": fingerprint(weights, inputs),
        },
    }


def _validate_asr_options(
    model: Path | None,
    asr_url: str | None,
    asr_model: str | None,
) -> None:
    if model is not None and (asr_url is not None or asr_model is not None):
        raise AsrError(
            "Use either --model DIR or --asr-url with --asr-model, not both.",
            ASR_OPTION_GUIDANCE,
        )
    if (asr_url is None) != (asr_model is None):
        raise AsrError(
            "Remote ASR requires both --asr-url (VIDEO_WALKTHROUGH_ASR_URL) "
            "and --asr-model (VIDEO_WALKTHROUGH_ASR_MODEL).",
            ASR_OPTION_GUIDANCE,
        )


def backend_config(
    media: dict,
    model: Path | None,
    ocr: str,
    asr_url: str | None = None,
    asr_model: str | None = None,
) -> tuple[dict, dict, dict[str, BackendInput]]:
    _validate_asr_options(model, asr_url, asr_model)
    settings = {"asr": None, "ocr": None}
    backends = {"asr": None, "ocr": None}
    inputs = {}
    if len(media["streams"]) > 1:
        if asr_url is not None and asr_model is not None:
            remote = validate_remote_asr(asr_url, asr_model)
            settings["asr"] = REMOTE_ASR_SETTINGS
            backends["asr"] = {
                "name": "openai-compatible-http",
                "base_url": remote.base_url,
                "model": remote.model,
            }
        else:
            settings["asr"], backends["asr"] = _local_asr_config(model, inputs)
    if ocr == "auto" and shutil.which("tesseract"):
        traineddata = tesseract_language_file()
        if traineddata is not None and traineddata.is_file():
            settings["ocr"] = OCR_SETTINGS
            backends["ocr"] = {
                "name": "tesseract",
                "version": run(["tesseract", "--version"]).splitlines()[0],
                "language_sha256": fingerprint(traineddata, inputs),
            }
    settings["ocr_request"] = ocr
    return settings, backends, inputs


def tesseract_language_file() -> Path | None:
    try:
        output = run(["tesseract", "--list-langs"]).splitlines()
    except EvidenceError:
        return None
    if not output or '"' not in output[0]:
        return None
    directory = Path(output[0].split('"')[1])
    language = OCR_SETTINGS["language"]
    return directory / f"{language}.traineddata"


def audio_pcm(source: Path, media: dict, wav: Path) -> np.ndarray:
    rate = ASR_SETTINGS["sample_rate"]
    audio = media["streams"][1]
    origin = media["time_origin"]
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-copyts",
            "-i",
            str(source),
            "-map",
            f"0:{audio['index']}",
            "-ac",
            "1",
            "-af",
            f"asetpts=PTS-({origin})/TB,aresample={rate}:async=1:"
            "min_comp=0:min_hard_comp=0:first_pts=0",
            "-c:a",
            "pcm_s16le",
            str(wav),
        ]
    )
    with wave.open(str(wav), "rb") as stream:
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")


def _speech_flags(
    words: list[dict],
    dbfs: float,
    logprob: float | None,
    no_speech: float | None,
) -> list[str]:
    quiet = ASR_SETTINGS["quiet_dbfs"]
    quiet_words = [
        w["end"] - w["start"] >= ASR_SETTINGS["quiet_word_min_seconds"] and w["rms_dbfs"] < quiet
        for w in words
    ]
    flags = []
    if dbfs < quiet or any(quiet_words):
        flags.append("quiet-audio")
    if logprob is not None and logprob < ASR_SETTINGS["low_logprob"]:
        flags.append("low-asr-confidence")
    if no_speech is not None and no_speech >= ASR_SETTINGS["no_speech_probability"]:
        flags.append("possible-non-speech")
    if any(
        w["probability"] is not None and w["probability"] < ASR_SETTINGS["low_word_probability"]
        for w in words
    ):
        flags.append("low-word-confidence")
    if not words:
        flags.append("missing-word-timestamps")
    return flags


def _word_probability(word: dict) -> float | None:
    raw = word.get("probability")
    if raw is None:
        raw = word.get("conf")
    return round(float(raw), 6) if raw is not None else None


def normalized_speech(raw: dict, pcm: np.ndarray) -> list[dict]:
    rate = ASR_SETTINGS["sample_rate"]
    duration = len(pcm) / rate

    def bound(value):
        return round(max(0.0, min(duration, float(value))), 6)

    def signal_dbfs(start, end):
        signal = pcm[round(start * rate) : round(end * rate)].astype(np.float32) / 32768
        power = float(np.mean(signal**2)) if signal.size else 0.0
        return round(10 * math.log10(max(power, 1e-12)), 2)

    segments = []
    for segment in raw["segments"]:
        start, end = bound(segment["start"]), bound(segment["end"])
        text = " ".join(segment["text"].split())
        if end <= start or not text:
            continue
        words = []
        for word in segment.get("words", ()):
            word_start = max(start, bound(word["start"]))
            word_end = min(end, bound(word["end"]))
            if word_end >= word_start and word["word"].strip():
                words.append(
                    {
                        "start": word_start,
                        "end": word_end,
                        "text": word["word"],
                        "probability": _word_probability(word),
                        "rms_dbfs": signal_dbfs(word_start, word_end),
                    }
                )

        words.sort(key=lambda w: w["start"])
        dbfs = signal_dbfs(start, end)
        raw_logprob = segment.get("avg_logprob")
        raw_no_speech = segment.get("no_speech_prob")
        logprob = float(raw_logprob) if raw_logprob is not None else None
        no_speech = float(raw_no_speech) if raw_no_speech is not None else None
        segments.append(
            {
                "start": start,
                "end": end,
                "text": text,
                "words": words,
                "flags": _speech_flags(words, dbfs, logprob, no_speech),
                "avg_logprob": logprob,
                "no_speech_probability": no_speech,
                "rms_dbfs": dbfs,
            }
        )
    return sorted(segments, key=lambda s: (s["start"], s["end"]))


def transcribe(
    source: Path,
    media: dict,
    model: Path,
    wav: Path,
    remote_asr: RemoteASRConfig | None = None,
) -> dict:
    if len(media["streams"]) == 1:
        return {"language": None, "flags": ["no-audio-stream"], "segments": []}
    pcm = audio_pcm(source, media, wav)
    wav.unlink()
    if not np.any(pcm):
        return {"language": None, "flags": ["silent-audio"], "segments": []}

    if remote_asr is not None:
        raw = transcribe_remote(pcm, REMOTE_ASR_SETTINGS["sample_rate"], remote_asr)
    else:
        # An absolute directory path keeps model loading local. Set the Hub's
        # offline mode before importing MLX Whisper as a second line of defense.
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            import mlx_whisper

            with redirect_stdout(sys.stderr):
                raw = mlx_whisper.transcribe(
                    pcm.astype(np.float32) / 32768,
                    path_or_hf_repo=str(model),
                    task="transcribe",
                    word_timestamps=ASR_SETTINGS["word_timestamps"],
                    condition_on_previous_text=ASR_SETTINGS["condition_on_previous_text"],
                    verbose=None,
                )
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise AsrError(
                f"Local MLX Whisper failed: {error}",
                "Check the local MLX Whisper model and installation, or drop --model and pass "
                "both --asr-url and --asr-model.",
            ) from error
    segments = normalized_speech(raw, pcm)
    return {
        "language": raw.get("language"),
        "flags": [] if segments else ["no-speech-detected"],
        "segments": segments,
    }


def recognize(path: Path, data_dir: Path) -> dict:
    tsv = run(
        [
            "tesseract",
            str(path),
            "stdout",
            "--tessdata-dir",
            str(data_dir),
            "-l",
            OCR_SETTINGS["language"],
            "--psm",
            str(OCR_SETTINGS["page_segmentation"]),
            "-c",
            "tessedit_create_tsv=1",
        ],
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    )
    words = [
        {
            "text": row["text"].strip(),
            "confidence": float(row["conf"]),
            "box": [int(row[k]) for k in ("left", "top", "width", "height")],
        }
        for row in csv.DictReader(tsv.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE)
        if row["level"] == "5" and row["text"].strip()
    ]
    return {
        "text": " ".join(w["text"] for w in words),
        "words": words,
        "flags": ["low-ocr-confidence"] if any(w["confidence"] < 50 for w in words) else [],
    }


def screen_text(paths: list[Path], data_dir: Path | None) -> list[dict | None]:
    if data_dir is None:
        return [None] * len(paths)
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(partial(recognize, data_dir=data_dir), paths))
