"""Field names and defaults for structured bundle views."""

TEXT_LIMIT = 500


FRAME_FIELDS = ("time", "change_start", "path", "reason", "global_delta", "tile_delta", "flags")
EVENT_FIELDS = (
    "kind",
    *FRAME_FIELDS,
    "end",
    "preceding_frame",
    "speech",
    "speech_truncated",
    "ocr",
    "ocr_truncated",
)
DEFAULT_EVENT_FIELDS = ("kind", "time", "path", "speech")
OVERVIEW_FIELDS = ("media", "flags", "counts", "transcript", "speech", "frames")
DEFAULT_OVERVIEW_FIELDS = ("media", "flags", "counts", "transcript", "speech")
