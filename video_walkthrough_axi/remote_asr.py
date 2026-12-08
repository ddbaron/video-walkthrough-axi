"""Opt-in remote OpenAI-compatible HTTP speech-to-text client."""

import http.client
import io
import ipaddress
import json
import math
import socket
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from dataclasses import dataclass

import numpy as np

from .media import AsrError, EvidenceError

REMOTE_CHUNK_SECONDS = 90
REMOTE_RESPONSE_FORMAT = "verbose_json"
REMOTE_TIMEOUT_SECONDS = 120
SEGMENT_PAUSE_SECONDS = 0.8

ASR_URL_GUIDANCE = "Fix --asr-url and --asr-model, or use --model DIR alone for local processing."
ASR_HOST_GUIDANCE = (
    "Use a loopback, private, or tailnet --asr-url host that resolves to a private address."
)
ASR_SERVER_GUIDANCE = (
    "Check that the ASR server is running and returns OpenAI-compatible responses, or use "
    "--model DIR alone for local processing."
)

_ALLOWED_V4 = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
)
_ALLOWED_V6 = (
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
)


@dataclass(frozen=True)
class RemoteASRConfig:
    base_url: str
    model: str


def is_allowed_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    networks = _ALLOWED_V4 if isinstance(address, ipaddress.IPv4Address) else _ALLOWED_V6
    return any(address in network for network in networks)


def ensure_private_host(hostname: str, port: int) -> None:
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None
    if ip is not None:
        if not is_allowed_ip(ip):
            raise AsrError(
                f"Remote ASR host '{hostname}' must be a loopback, private, or tailnet address.",
                ASR_HOST_GUIDANCE,
            )
        return
    try:
        records = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as error:
        raise AsrError(
            f"Could not resolve remote ASR host '{hostname}': {error}", ASR_HOST_GUIDANCE
        ) from error
    if not records:
        raise AsrError(f"Could not resolve remote ASR host '{hostname}'.", ASR_HOST_GUIDANCE)
    for record in records:
        resolved = ipaddress.ip_address(record[4][0].split("%", 1)[0])
        if not is_allowed_ip(resolved):
            raise AsrError(
                f"Remote ASR host '{hostname}' resolves to non-private address {resolved}.",
                ASR_HOST_GUIDANCE,
            )


def validate_remote_asr(url: str, model: str) -> RemoteASRConfig:
    cleaned_model = model.strip()
    if not cleaned_model:
        raise AsrError("--asr-model must be a non-empty model name.", ASR_URL_GUIDANCE)
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise AsrError(
            "--asr-url must be an http:// or https:// URL with a hostname.", ASR_URL_GUIDANCE
        )
    if parsed.username is not None or parsed.password is not None:
        raise AsrError("--asr-url must not include embedded credentials.", ASR_URL_GUIDANCE)
    if parsed.query or parsed.fragment:
        raise AsrError("--asr-url must not include a query string or fragment.", ASR_URL_GUIDANCE)
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as error:
        raise AsrError(f"Invalid port in --asr-url: {error}", ASR_URL_GUIDANCE) from error
    ensure_private_host(parsed.hostname, port)
    base_url = urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", "")
    )
    return RemoteASRConfig(base_url=base_url, model=cleaned_model)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AsrError(
            "Remote ASR server attempted an HTTP redirect, which is not allowed.",
            ASR_SERVER_GUIDANCE,
        )


def encode_wav_bytes(pcm: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(np.asarray(pcm, dtype="<i2").tobytes())
    return buffer.getvalue()


def encode_multipart(
    fields: list[tuple[str, str]],
    file_field: tuple[str, str, bytes, str],
) -> tuple[bytes, str]:
    boundary = f"vwa-{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    field_name, filename, content, content_type = file_field
    chunks.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode()
    )
    chunks.append(content)
    chunks.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def post_transcription(
    base_url: str,
    model: str,
    wav_bytes: bytes,
    filename: str,
    *,
    timeout: float = REMOTE_TIMEOUT_SECONDS,
) -> dict:
    endpoint = f"{base_url}/audio/transcriptions"
    body, content_type = encode_multipart(
        [
            ("model", model),
            ("response_format", REMOTE_RESPONSE_FORMAT),
            ("timestamp_granularities[]", "word"),
        ],
        ("file", filename, wav_bytes, "audio/wav"),
    )
    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": content_type, "Accept": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    try:
        with opener.open(request, timeout=timeout) as response:
            raw_body = response.read()
    except urllib.error.HTTPError as error:
        try:
            detail = error.read(300).decode("utf-8", errors="replace").strip()
        except (http.client.HTTPException, OSError):
            detail = ""
        suffix = f": {detail}" if detail else ""
        raise AsrError(f"Remote ASR HTTP {error.code}{suffix}", ASR_SERVER_GUIDANCE) from error
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        http.client.HTTPException,
    ) as error:
        reason = getattr(error, "reason", error)
        raise AsrError(f"Remote ASR request failed: {reason}", ASR_SERVER_GUIDANCE) from error
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AsrError(f"Remote ASR returned invalid JSON: {error}", ASR_SERVER_GUIDANCE) from error
    if not isinstance(payload, dict):
        raise AsrError("Remote ASR returned an unexpected response payload.", ASR_SERVER_GUIDANCE)
    return payload


def _finite_float(value: object, field: str) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise AsrError(
            f"Remote ASR returned a non-numeric {field}.", ASR_SERVER_GUIDANCE
        ) from error
    if not math.isfinite(numeric):
        raise AsrError(f"Remote ASR returned a non-finite {field}.", ASR_SERVER_GUIDANCE)
    return numeric


def _text_field(value: object, field: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise AsrError(f"Remote ASR returned a non-string {field}.", ASR_SERVER_GUIDANCE)
    return value


def _bound_shift(value: object, offset: float, chunk_duration: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise AsrError(
            "Remote ASR returned a non-numeric timestamp.", ASR_SERVER_GUIDANCE
        ) from error
    if not math.isfinite(numeric):
        raise AsrError("Remote ASR returned a non-finite timestamp.", ASR_SERVER_GUIDANCE)
    return offset + max(0.0, min(chunk_duration, numeric))


def _shift_words(raw_words: object, offset: float, chunk_duration: float) -> list[dict]:
    if not isinstance(raw_words, list):
        raise AsrError("Remote ASR returned a malformed words list.", ASR_SERVER_GUIDANCE)
    shifted = []
    for item in raw_words:
        if not isinstance(item, dict) or not {"word", "start", "end"}.issubset(item):
            raise AsrError("Remote ASR returned a malformed word entry.", ASR_SERVER_GUIDANCE)
        start = _bound_shift(item["start"], offset, chunk_duration)
        end = _bound_shift(item["end"], offset, chunk_duration)
        word_text = _text_field(item["word"], "word")
        if end < start or not word_text.strip():
            continue
        prob = _finite_float(item.get("probability"), "word probability")
        if prob is None:
            prob = _finite_float(item.get("conf"), "word confidence")
        shifted.append({"word": word_text, "start": start, "end": end, "probability": prob})
    shifted.sort(key=lambda w: (w["start"], w["end"]))
    return shifted


def _ends_sentence(word_text: str) -> bool:
    stripped = word_text.strip().rstrip("\"'”’)]}")
    return stripped.endswith((".", "!", "?"))


def _split_words_into_segments(
    words: list[dict],
    *,
    avg_logprob: float | None = None,
    no_speech_prob: float | None = None,
) -> list[dict]:
    if not words:
        return []
    groups: list[list[dict]] = [[words[0]]]
    for word in words[1:]:
        prev = groups[-1][-1]
        if word["start"] - prev["end"] >= SEGMENT_PAUSE_SECONDS or _ends_sentence(prev["word"]):
            groups.append([word])
        else:
            groups[-1].append(word)
    return [
        {
            "start": group[0]["start"],
            "end": group[-1]["end"],
            "text": " ".join(w["word"].strip() for w in group if w["word"].strip()),
            "words": group,
            "avg_logprob": avg_logprob,
            "no_speech_prob": no_speech_prob,
        }
        for group in groups
    ]


def _attach_words(segments: list[dict], words: list[dict]) -> None:
    if not segments or not words:
        return
    for word in words:
        mid = (word["start"] + word["end"]) / 2
        target = next(
            (seg for seg in segments if seg["start"] <= mid <= seg["end"]),
            None,
        )
        if target is None:
            target = min(
                segments,
                key=lambda seg: min(abs(mid - seg["start"]), abs(mid - seg["end"])),
            )
        target["words"].append(word)


def _finalize_segments(segments: list[dict]) -> list[dict]:
    for segment in segments:
        words = segment["words"]
        if words and segment["end"] <= segment["start"]:
            segment["start"] = words[0]["start"]
            segment["end"] = words[-1]["end"]
        if not segment["text"].strip() and words:
            segment["text"] = " ".join(
                word["word"].strip() for word in words if word["word"].strip()
            )
    return segments


def _chunk_segments(payload: dict, offset: float, chunk_duration: float) -> list[dict]:
    raw_segments = payload.get("segments") or []
    raw_words = payload.get("words") or []
    if not isinstance(raw_segments, list):
        raise AsrError("Remote ASR returned a malformed segments list.", ASR_SERVER_GUIDANCE)
    shifted_words = _shift_words(raw_words, offset, chunk_duration)
    if len(raw_segments) <= 1 and shifted_words:
        single = raw_segments[0] if raw_segments else {}
        if not isinstance(single, dict):
            raise AsrError("Remote ASR returned a malformed segment entry.", ASR_SERVER_GUIDANCE)
        return _split_words_into_segments(
            shifted_words,
            avg_logprob=_finite_float(single.get("avg_logprob"), "avg_logprob"),
            no_speech_prob=_finite_float(single.get("no_speech_prob"), "no_speech_prob"),
        )
    if raw_segments:
        segments = []
        has_nested = False
        for seg in raw_segments:
            if not isinstance(seg, dict) or not {"start", "end"}.issubset(seg):
                raise AsrError(
                    "Remote ASR returned a malformed segment entry.", ASR_SERVER_GUIDANCE
                )
            nested = _shift_words(seg.get("words") or [], offset, chunk_duration)
            has_nested = has_nested or bool(nested)
            segments.append(
                {
                    "start": _bound_shift(seg["start"], offset, chunk_duration),
                    "end": _bound_shift(seg["end"], offset, chunk_duration),
                    "text": _text_field(seg.get("text"), "segment text"),
                    "words": nested,
                    "avg_logprob": _finite_float(seg.get("avg_logprob"), "avg_logprob"),
                    "no_speech_prob": _finite_float(seg.get("no_speech_prob"), "no_speech_prob"),
                }
            )
        if shifted_words and not has_nested:
            _attach_words(segments, shifted_words)
        return _finalize_segments(segments)
    text = _text_field(payload.get("text"), "text").strip()
    if not text:
        return []
    return [
        {
            "start": offset,
            "end": offset + chunk_duration,
            "text": text,
            "words": [],
            "avg_logprob": None,
            "no_speech_prob": None,
        }
    ]


def transcribe_remote(
    pcm: np.ndarray,
    sample_rate: int,
    config: RemoteASRConfig,
    *,
    chunk_seconds: int = REMOTE_CHUNK_SECONDS,
) -> dict:
    chunk_samples = int(chunk_seconds * sample_rate)
    if chunk_samples <= 0:
        raise EvidenceError("Remote ASR chunk_seconds must be positive.")
    segments: list[dict] = []
    language: str | None = None
    for index, start_sample in enumerate(range(0, len(pcm), chunk_samples)):
        chunk = pcm[start_sample : start_sample + chunk_samples]
        offset = start_sample / sample_rate
        chunk_duration = len(chunk) / sample_rate
        wav_bytes = encode_wav_bytes(chunk, sample_rate)
        payload = post_transcription(
            config.base_url,
            config.model,
            wav_bytes,
            f"chunk-{index:04d}.wav",
        )
        if language is None and isinstance(payload.get("language"), str) and payload["language"]:
            language = payload["language"]
        segments.extend(_chunk_segments(payload, offset, chunk_duration))
    return {"language": language, "segments": segments}
