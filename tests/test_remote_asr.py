import http.server
import io
import json
import os
import socket
import subprocess
import threading
import wave

import numpy as np
import pytest
from cli_helpers import draft, manifest_of, toon

from video_walkthrough_axi import bundle as bundles
from video_walkthrough_axi import evidence, remote_asr, views
from video_walkthrough_axi.media import EvidenceError


def _make_audio_video(video, destination, *, duration=1.5, itsoffset=0.0):
    command = ["ffmpeg", "-y", "-v", "error", "-i", str(video)]
    if itsoffset:
        command += ["-itsoffset", str(itsoffset)]
    command += [
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=16000:duration={duration}",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "copy",
        "-c:a",
        "pcm_s16le",
        str(destination),
    ]
    subprocess.run(command, check=True)


class _MockSTTServer:
    def __init__(self, handler_fn):
        self.requests = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                outer.requests.append(
                    {
                        "path": self.path,
                        "content_type": self.headers.get("Content-Type", ""),
                        "body": body,
                    }
                )
                status, headers, payload = handler_fn(self.path, body, len(outer.requests) - 1)
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8080/v1",
        "http://127.0.0.1:8080/v1/",
        "http://[::1]:8080/v1",
        "http://10.0.0.5:8080/v1",
        "http://172.16.4.2:8080/v1",
        "http://192.168.1.50:8080/v1",
        "http://100.64.0.10:8080/v1",
        "http://[fd7a:115c:a1e0::1]:8080/v1",
        "http://[::ffff:100.64.0.10]:8080/v1",
    ],
)
def test_validate_remote_asr_allows_loopback_private_and_tailnet(url):
    config = remote_asr.validate_remote_asr(url, " tdt-0.6b-v3-f16 ")
    assert config.model == "tdt-0.6b-v3-f16"
    assert not config.base_url.endswith("/")


@pytest.mark.parametrize(
    "url",
    [
        "https://8.8.8.8/v1",
        "http://1.1.1.1:8080/v1",
        "http://[2606:4700::1]:8080/v1",
        "http://169.254.169.254/latest",
        "http://[fe80::1]:8080/v1",
        "http://0.0.0.0:8080/v1",
        "file:///etc/passwd",
        "ftp://127.0.0.1/v1",
        "http://user:pass@127.0.0.1:8080/v1",
        "http://127.0.0.1:8080/v1?token=abc",
        "http://127.0.0.1:8080/v1#frag",
    ],
)
def test_validate_remote_asr_rejects_public_and_unsafe_urls(url):
    with pytest.raises(EvidenceError):
        remote_asr.validate_remote_asr(url, "tdt-0.6b-v3-f16")


def test_validate_remote_asr_checks_dns_resolution(monkeypatch):
    def fake_getaddrinfo(host, port, type=0):
        if host == "stt.tailnet.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("100.64.0.10", port))]
        if host == "mixed.example":
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("100.64.0.10", port)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
            ]
        raise socket.gaierror("not found")

    monkeypatch.setattr(remote_asr.socket, "getaddrinfo", fake_getaddrinfo)
    config = remote_asr.validate_remote_asr("http://stt.tailnet.example:8080/v1", "m")
    assert config.base_url == "http://stt.tailnet.example:8080/v1"
    with pytest.raises(EvidenceError, match="non-private address"):
        remote_asr.validate_remote_asr("http://mixed.example:8080/v1", "m")
    with pytest.raises(EvidenceError, match="Could not resolve"):
        remote_asr.validate_remote_asr("http://missing.invalid:8080/v1", "m")
    with pytest.raises(EvidenceError, match="non-empty"):
        remote_asr.validate_remote_asr("http://127.0.0.1:8080/v1", "   ")


def test_cli_mutual_exclusivity_and_required_pair(demo, tmp_path):
    source, _ = demo
    bundle = tmp_path / "bundle"
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    both = toon(
        "prepare",
        source,
        "--out",
        bundle,
        "--model",
        model_dir,
        "--asr-url",
        "http://127.0.0.1:8080/v1",
        "--asr-model",
        "tdt-0.6b-v3-f16",
        code=1,
    )
    assert "not both" in both["error"]
    url_only = toon(
        "prepare",
        source,
        "--out",
        bundle,
        "--asr-url",
        "http://127.0.0.1:8080/v1",
        code=1,
    )
    assert "requires both" in url_only["error"]
    model_only = toon(
        "prepare",
        source,
        "--out",
        bundle,
        "--asr-model",
        "tdt-0.6b-v3-f16",
        code=1,
    )
    assert "requires both" in model_only["error"]


@pytest.mark.parametrize("setting", ["VIDEO_WALKTHROUGH_ASR_URL", "VIDEO_WALKTHROUGH_ASR_MODEL"])
def test_prepare_requires_both_environment_defaults(demo, tmp_path, setting):
    source, _ = demo
    env = os.environ.copy()
    env.pop("VIDEO_WALKTHROUGH_ASR_URL", None)
    env.pop("VIDEO_WALKTHROUGH_ASR_MODEL", None)
    env[setting] = "configured"
    result = toon("prepare", source, "--out", tmp_path / "bundle", env=env, code=1)
    assert "requires both" in result["error"]
    assert "VIDEO_WALKTHROUGH_ASR_URL" in result["error"]
    assert "VIDEO_WALKTHROUGH_ASR_MODEL" in result["error"]


def test_prepare_skips_remote_asr_without_audio(demo, tmp_path):
    source, _ = demo
    env = {
        **os.environ,
        "VIDEO_WALKTHROUGH_ASR_URL": "http://unavailable.invalid/v1",
        "VIDEO_WALKTHROUGH_ASR_MODEL": "remote-model",
    }
    result = toon("prepare", source, "--out", tmp_path / "bundle", env=env)
    assert result["asr_backend"] is None


def test_prepare_local_model_ignores_remote_asr_defaults(demo, tmp_path):
    source, _ = demo
    narrated = tmp_path / "narrated.mkv"
    _make_audio_video(source, narrated)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    env = {
        **os.environ,
        "VIDEO_WALKTHROUGH_ASR_URL": "https://8.8.8.8/v1",
        "VIDEO_WALKTHROUGH_ASR_MODEL": "remote-model",
    }
    result = toon(
        "prepare", narrated, "--out", tmp_path / "bundle", "--model", model, env=env, code=1
    )
    assert "needs weights" in result["error"]


def test_chunking_restores_offsets_and_parses_parakeet_schema():
    sample_rate = 16000
    pcm = np.full(int(5.0 * sample_rate), 5000, dtype="<i2")
    wav_durations = []

    def handle(path, body, index):
        assert path == "/v1/audio/transcriptions"
        assert b'name="model"\r\n\r\ntdt-0.6b-v3-f16\r\n' in body
        assert b'name="response_format"\r\n\r\nverbose_json\r\n' in body
        assert b'name="timestamp_granularities[]"\r\n\r\nword\r\n' in body
        wav_start = body.index(b"RIFF")
        wav_end = body.rindex(b"\r\n--vwa-")
        with wave.open(io.BytesIO(body[wav_start:wav_end]), "rb") as stream:
            assert stream.getnchannels() == 1
            assert stream.getsampwidth() == 2
            assert stream.getframerate() == sample_rate
            wav_durations.append(stream.getnframes() / sample_rate)
        payload = {
            "language": "en",
            "text": f"Chunk {index}.",
            "segments": [{"id": 0, "start": 0.0, "end": 1.8, "text": f"Chunk {index}."}],
            "words": [
                {"word": "Chunk", "start": 0.1, "end": 0.4, "conf": 0.99},
                {"word": f"{index}.", "start": 0.5, "end": 0.9, "conf": 0.95},
            ],
        }
        return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode()

    with _MockSTTServer(handle) as server:
        config = remote_asr.RemoteASRConfig(server.base_url, "tdt-0.6b-v3-f16")
        raw = remote_asr.transcribe_remote(pcm, sample_rate, config, chunk_seconds=2)

    assert wav_durations == [2.0, 2.0, 1.0]
    assert raw["language"] == "en"
    assert len(raw["segments"]) == 3
    assert [round(seg["start"], 3) for seg in raw["segments"]] == [0.1, 2.1, 4.1]
    assert [round(seg["end"], 3) for seg in raw["segments"]] == [0.9, 2.9, 4.9]
    normalized = evidence.normalized_speech(raw, pcm)
    assert all(seg["avg_logprob"] is None for seg in normalized)
    assert all(seg["no_speech_probability"] is None for seg in normalized)
    assert normalized[1]["words"][0]["probability"] == 0.99
    assert normalized[2]["words"][1]["start"] == pytest.approx(4.5)


def test_word_joining_and_unknown_confidence_silence_grouping(demo, tmp_path):
    source, _ = demo
    narrated = tmp_path / "narrated.mkv"
    _make_audio_video(source, narrated, duration=4.0, itsoffset=0.4)

    def handle(path, body, index):
        payload = {
            "language": "en",
            "text": "Quiet hallucination. Clear spoken words.",
            "segments": [
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 4.0,
                    "text": "Quiet hallucination. Clear spoken words.",
                }
            ],
            "words": [
                # Falls inside the 0.0..0.4s silent lead-in before itsoffset=0.4s.
                {"word": "Quiet", "start": 0.05, "end": 0.2, "conf": 0.2},
                {"word": "hallucination.", "start": 0.2, "end": 0.35, "conf": 0.9},
                # Falls inside the loud 0.4..1.5s opening screen interval.
                {"word": "Clear", "start": 0.5, "end": 0.7, "conf": 0.98},
                {"word": "spoken", "start": 0.75, "end": 0.95, "conf": 0.97},
                {"word": "words.", "start": 1.0, "end": 1.2, "conf": 0.99},
            ],
        }
        return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode()

    bundle = tmp_path / "bundle"
    with _MockSTTServer(handle) as server:
        env = {
            **os.environ,
            "VIDEO_WALKTHROUGH_ASR_URL": server.base_url,
            "VIDEO_WALKTHROUGH_ASR_MODEL": "tdt-0.6b-v3-f16",
        }
        first = toon(
            "prepare",
            narrated,
            "--out",
            bundle,
            "--ocr",
            "off",
            env=env,
        )
        assert not first["cache_hit"]
        assert first["asr_backend"] == "openai-compatible-http"
        assert first["speech_segments"] == 2
        assert len(server.requests) == 1

        # Same URL and model must hit cache without making another HTTP request.
        second = toon(
            "prepare",
            narrated,
            "--out",
            bundle,
            "--asr-url",
            server.base_url,
            "--asr-model",
            "tdt-0.6b-v3-f16",
            "--ocr",
            "off",
            env={**env, "VIDEO_WALKTHROUGH_ASR_URL": "https://8.8.8.8/v1"},
        )
        assert second["cache_hit"]
        assert len(server.requests) == 1

        # Different model must miss cache and fingerprint the new model.
        third = toon(
            "prepare",
            narrated,
            "--out",
            bundle,
            "--asr-model",
            "other-model",
            "--ocr",
            "off",
            env=env,
        )
        assert not third["cache_hit"]
        assert len(server.requests) == 2

    manifest = manifest_of(bundle)
    assert manifest["backends"]["asr"] == {
        "name": "openai-compatible-http",
        "base_url": server.base_url,
        "model": "other-model",
    }
    assert manifest["settings"]["asr"]["chunk_seconds"] == remote_asr.REMOTE_CHUNK_SECONDS
    assert manifest["settings"]["asr"]["response_format"] == "verbose_json"

    transcript = json.loads((bundle / manifest["artifacts"]["transcript"]["path"]).read_text())
    seg0, seg1 = transcript["segments"]
    assert seg0["avg_logprob"] is None
    assert seg0["no_speech_probability"] is None
    assert "quiet-audio" in seg0["flags"]
    assert "low-word-confidence" in seg0["flags"]
    assert "low-asr-confidence" not in seg0["flags"]
    assert seg1["flags"] == []

    summary = toon("overview", bundle)
    assert summary["speech"][0]["omitted_segments"] == 1
    assert "likely-silence-hallucination" in summary["speech"][0]["flags"]
    assert summary["speech"][1]["text"] == "Clear spoken words."

    md = draft(bundle)
    assert "Clear spoken words." in md
    assert "Clearspokenwords" not in md


def test_join_words_preserves_whisper_and_bare_tokens():
    assert views._join_words([" Hello", " world,"]) == "Hello world,"
    assert views._join_words(["Continue", " carefully"]) == "Continue carefully"
    assert views._join_words([" don", "'t"]) == "don't"
    assert views._join_words(["Hello", "world,"]) == "Hello world,"


def test_remote_asr_fails_fast_without_fallback(demo, tmp_path, monkeypatch):
    source, _ = demo
    narrated = tmp_path / "narrated.mkv"
    _make_audio_video(source, narrated, duration=1.0)
    bundle = tmp_path / "bundle"

    def handle_500(path, body, index):
        return 500, {"Content-Type": "text/plain"}, b"backend overloaded"

    with _MockSTTServer(handle_500) as server:
        with pytest.raises(EvidenceError, match="Remote ASR HTTP 500: backend overloaded"):
            bundles.prepare(
                narrated,
                bundle,
                None,
                "off",
                asr_url=server.base_url,
                asr_model="tdt-0.6b-v3-f16",
            )
    assert not (bundle / "manifest.json").exists()

    def handle_redirect(path, body, index):
        return 302, {"Location": "http://8.8.8.8/v1/audio/transcriptions"}, b""

    with _MockSTTServer(handle_redirect) as server:
        with pytest.raises(EvidenceError, match="redirect"):
            bundles.prepare(
                narrated,
                bundle,
                None,
                "off",
                asr_url=server.base_url,
                asr_model="tdt-0.6b-v3-f16",
            )
    assert not (bundle / "manifest.json").exists()

    def handle_truncated(path, body, index):
        return (
            200,
            {"Content-Type": "application/json", "Content-Length": "4096"},
            b'{"language": "en"',
        )

    with _MockSTTServer(handle_truncated) as server:
        with pytest.raises(EvidenceError, match="Remote ASR request failed"):
            bundles.prepare(
                narrated,
                bundle,
                None,
                "off",
                asr_url=server.base_url,
                asr_model="tdt-0.6b-v3-f16",
            )
    assert not (bundle / "manifest.json").exists()


def test_multi_segment_attaches_top_level_words_and_quiet_high_conf_stays_visible():
    pcm = np.full(16000 * 3, 20, dtype="<i2")  # quiet audio (< -42 dBFS)
    payload = {
        "language": "en",
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.2, "text": "Open menu"},
            {"id": 1, "start": 1.5, "end": 2.8, "text": "Save form"},
        ],
        "words": [
            {"word": "Open", "start": 0.1, "end": 0.5, "conf": 0.95},
            {"word": "menu", "start": 0.6, "end": 1.0, "conf": 0.92},
            {"word": "Save", "start": 1.6, "end": 2.0, "conf": 0.94},
            {"word": "form", "start": 2.1, "end": 2.6, "conf": 0.96},
        ],
    }
    segments = remote_asr._chunk_segments(payload, offset=0.0, chunk_duration=3.0)
    assert len(segments) == 2
    assert [w["word"] for w in segments[0]["words"]] == ["Open", "menu"]
    assert [w["word"] for w in segments[1]["words"]] == ["Save", "form"]
    normalized = evidence.normalized_speech({"segments": segments}, pcm)
    for seg in normalized:
        assert seg["avg_logprob"] is None
        assert seg["no_speech_probability"] is None
        assert seg["flags"] == ["quiet-audio"]


def test_multi_segment_blank_text_keeps_top_level_words():
    pcm = np.full(16000 * 3, 5000, dtype="<i2")
    payload = {
        "language": "en",
        "segments": [
            {"start": 0.0, "end": 1.2},
            {"start": 1.5, "end": 2.8},
        ],
        "words": [
            {"word": "Open", "start": 0.1, "end": 0.5, "conf": 0.95},
            {"word": "menu", "start": 0.6, "end": 1.0, "conf": 0.92},
            {"word": "Save", "start": 1.6, "end": 2.0, "conf": 0.94},
            {"word": "form", "start": 2.1, "end": 2.6, "conf": 0.96},
        ],
    }
    segments = remote_asr._chunk_segments(payload, offset=0.0, chunk_duration=3.0)
    assert [seg["text"] for seg in segments] == ["Open menu", "Save form"]
    normalized = evidence.normalized_speech({"segments": segments}, pcm)
    assert [seg["text"] for seg in normalized] == ["Open menu", "Save form"]
    assert [word["text"] for word in normalized[0]["words"]] == ["Open", "menu"]
    assert [word["text"] for word in normalized[1]["words"]] == ["Save", "form"]


def test_zero_length_segment_keeps_attached_words():
    pcm = np.full(16000 * 3, 5000, dtype="<i2")
    payload = {
        "segments": [
            {"start": 1.0, "end": 1.0},
            {"start": 2.0, "end": 3.0, "text": "Next"},
        ],
        "words": [{"word": "Open", "start": 1.0, "end": 1.4, "conf": 0.9}],
    }
    segments = remote_asr._chunk_segments(payload, offset=0.0, chunk_duration=3.0)
    assert segments[0]["text"] == "Open"
    assert segments[0]["start"] == pytest.approx(1.0)
    assert segments[0]["end"] == pytest.approx(1.4)
    normalized = evidence.normalized_speech({"segments": segments}, pcm)
    assert [seg["text"] for seg in normalized] == ["Open", "Next"]


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        (
            {
                "segments": [{"start": 0.0, "end": 1.0, "text": "Hi"}],
                "words": [{"word": "Hi", "start": 0.1, "end": 0.4, "conf": "high"}],
            },
            "word confidence",
        ),
        (
            {
                "segments": [{"start": 0.0, "end": 1.0, "text": "Hi"}],
                "words": [{"word": "Hi", "start": 0.1, "end": 0.4, "probability": "high"}],
            },
            "word probability",
        ),
        (
            {
                "segments": [
                    {"start": 0.0, "end": 1.0, "text": "Hi", "avg_logprob": "n/a"},
                    {"start": 1.0, "end": 2.0, "text": "There"},
                ],
                "words": [{"word": "Hi", "start": 0.1, "end": 0.4, "conf": 0.9}],
            },
            "avg_logprob",
        ),
    ],
)
def test_malformed_remote_numeric_fields_fail_fast(payload, field):
    with pytest.raises(EvidenceError, match=field):
        remote_asr._chunk_segments(payload, offset=0.0, chunk_duration=2.0)


def test_non_finite_remote_confidence_fails_fast():
    pcm = np.full(16000, 5000, dtype="<i2")

    def handle(path, body, index):
        payload = {
            "segments": [{"start": 0.0, "end": 1.0, "text": "Hi"}],
            "words": [{"word": "Hi", "start": 0.1, "end": 0.4, "conf": float("nan")}],
        }
        return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode()

    with _MockSTTServer(handle) as server:
        config = remote_asr.RemoteASRConfig(server.base_url, "tdt-0.6b-v3-f16")
        with pytest.raises(EvidenceError, match="word confidence"):
            remote_asr.transcribe_remote(pcm, 16000, config)


def test_non_finite_remote_timestamp_fails_fast_from_json():
    pcm = np.full(16000, 5000, dtype="<i2")

    def handle(path, body, index):
        payload = {
            "segments": [{"start": 0.0, "end": 1.0, "text": "Hi there"}],
            "words": [
                {"word": "Hi", "start": 0.1, "end": 0.4, "conf": 0.9},
                {"word": "there", "start": float("nan"), "end": 0.8, "conf": 0.9},
            ],
        }
        return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode()

    with _MockSTTServer(handle) as server:
        config = remote_asr.RemoteASRConfig(server.base_url, "tdt-0.6b-v3-f16")
        with pytest.raises(EvidenceError, match="non-finite timestamp"):
            remote_asr.transcribe_remote(pcm, 16000, config)


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        (
            {
                "segments": [{"start": 0.0, "end": 1.0, "text": "Hi"}],
                "words": [{"word": "Hi", "start": 0.1, "end": 0.4, "conf": 10**400}],
            },
            "word confidence",
        ),
        (
            {
                "segments": [{"start": 0.0, "end": 1.0, "text": "Hi"}],
                "words": [{"word": "Hi", "start": 10**400, "end": 0.4, "conf": 0.9}],
            },
            "timestamp",
        ),
        (
            {
                "segments": [
                    {"start": 0.0, "end": 1.0, "text": "Hi", "avg_logprob": 10**400},
                    {"start": 1.0, "end": 2.0, "text": "There"},
                ],
                "words": [{"word": "Hi", "start": 0.1, "end": 0.4, "conf": 0.9}],
            },
            "avg_logprob",
        ),
    ],
)
def test_overflowing_remote_numeric_fields_fail_fast(payload, field):
    with pytest.raises(EvidenceError, match=field):
        remote_asr._chunk_segments(payload, offset=0.0, chunk_duration=2.0)


def test_null_remote_text_is_not_coerced_to_none_literal():
    pcm = np.full(16000 * 2, 5000, dtype="<i2")
    empty = remote_asr._chunk_segments({"text": None, "segments": [], "words": []}, 0.0, 1.0)
    assert empty == []
    payload = {
        "segments": [
            {"start": 0.0, "end": 1.0, "text": None},
            {"start": 1.0, "end": 2.0, "text": None},
        ],
        "words": [
            {"word": None, "start": 0.1, "end": 0.4, "conf": 0.9},
            {"word": "Open", "start": 0.5, "end": 0.8, "conf": 0.9},
            {"word": "Save", "start": 1.1, "end": 1.4, "conf": 0.9},
        ],
    }
    segments = remote_asr._chunk_segments(payload, offset=0.0, chunk_duration=2.0)
    assert [seg["text"] for seg in segments] == ["Open", "Save"]
    normalized = evidence.normalized_speech({"segments": segments}, pcm)
    assert [seg["text"] for seg in normalized] == ["Open", "Save"]


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({"text": 5, "segments": [], "words": []}, "text"),
        ({"segments": [{"start": 0.0, "end": 1.0, "text": 5}]}, "segment text"),
        (
            {
                "segments": [{"start": 0.0, "end": 1.0, "text": "Hi"}],
                "words": [{"word": 5, "start": 0.1, "end": 0.4, "conf": 0.9}],
            },
            "word",
        ),
    ],
)
def test_non_string_remote_text_fails_fast(payload, field):
    with pytest.raises(EvidenceError, match=field):
        remote_asr._chunk_segments(payload, offset=0.0, chunk_duration=1.0)
