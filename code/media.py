"""Validate inline media and report the facts needed to bound its token cost.

Only header fields are read: image dimensions for PNG and JPEG, and for MP4
the movie, track and media header durations. The supplied creatives are JPEG
and MP4 only. The MP4 duration is the longest of those headers. A file is
rejected rather than guessed when its header does not match its declared type,
its boxes do not exactly tile the file and each container (truncated or
overrunning), a required box is missing or repeated, any duration is zero for
the movie or undefined anywhere, a timescale is zero, or it is fragmented (its
length is spread across movie fragments).
"""

import struct
from dataclasses import dataclass

MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".mp4": "video/mp4"}
_JPEG_FRAMES = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
_JPEG_STANDALONE = {0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8}
_MAX_DIMENSION = 65_535


@dataclass(frozen=True)
class MediaFacts:
    mime_type: str
    width: int | None = None
    height: int | None = None
    duration_seconds: float | None = None


class MediaError(ValueError):
    """The media is unsupported or does not match its declared type."""


def inspect(mime_type: str, content: bytes) -> MediaFacts:
    if not isinstance(content, (bytes, bytearray)):
        raise MediaError("Media content must be bytes")
    readers = {"image/png": _png, "image/jpeg": _jpeg, "video/mp4": _mp4}
    reader = readers.get(mime_type)
    if reader is None:
        raise MediaError("Unsupported media type")
    try:
        facts = reader(bytes(content))
    except (struct.error, IndexError):
        facts = None
    if facts is None:
        raise MediaError(f"Content is not a readable {mime_type} file")
    return facts


def _image(mime_type, width, height):
    if not (0 < width <= _MAX_DIMENSION and 0 < height <= _MAX_DIMENSION):
        return None
    return MediaFacts(mime_type, width=width, height=height)


def _png(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", data[16:24])
    return _image("image/png", width, height)


def _jpeg(data):
    if data[:2] != b"\xff\xd8":
        return None
    index = 2
    while index + 4 <= len(data):
        if data[index] != 0xFF:
            return None
        marker = data[index + 1]
        if marker == 0xFF:
            index += 1
            continue
        if marker in _JPEG_STANDALONE:
            index += 2
            continue
        if marker == 0xD9:
            return None
        length = struct.unpack(">H", data[index + 2:index + 4])[0]
        if length < 2:
            return None
        if marker in _JPEG_FRAMES:
            height, width = struct.unpack(">HH", data[index + 5:index + 9])
            return _image("image/jpeg", width, height)
        index += 2 + length
    return None


def _boxes(data, start, end):
    """Return (type, payload_start, box_end) for boxes that exactly tile data[start:end]."""
    boxes, index = [], start
    while index < end:
        if index + 8 > end:
            raise MediaError("MP4 box header is truncated")
        size, kind = struct.unpack(">I4s", data[index:index + 8])
        header = 8
        if size == 1:
            if index + 16 > end:
                raise MediaError("MP4 box header is truncated")
            size = struct.unpack(">Q", data[index + 8:index + 16])[0]
            header = 16
        elif size == 0:
            size = end - index
        if size < header or index + size > end:
            raise MediaError("MP4 box size is invalid or overruns its container")
        boxes.append((kind, index + header, index + size))
        index += size
    return boxes


def _only(boxes, kind):
    found = [(start, end) for box, start, end in boxes if box == kind]
    if len(found) != 1:
        raise MediaError(f"MP4 needs exactly one {kind.decode()} box")
    return found[0]


def _header_duration(data, payload, end, version_offsets):
    """(timescale, duration) from an mvhd or mdhd body; None duration means undefined."""
    version = data[payload]
    if version not in version_offsets:
        raise MediaError("Unsupported MP4 header version")
    offset, layout, unknown = version_offsets[version]
    size = struct.calcsize(layout)
    if payload + offset + size > end:
        raise MediaError("MP4 header is truncated")
    timescale, duration = struct.unpack(layout, data[payload + offset:payload + offset + size])
    if timescale == 0:
        raise MediaError("MP4 timescale is zero")
    return timescale, (None if duration == unknown else duration)


_TIME_HEADER = {0: (12, ">II", 0xFFFFFFFF), 1: (20, ">IQ", 0xFFFFFFFFFFFFFFFF)}


def _track_header_duration(data, payload, end):
    version = data[payload]
    offset, layout, unknown = {0: (20, ">I", 0xFFFFFFFF), 1: (28, ">Q", 0xFFFFFFFFFFFFFFFF)}.get(
        version, (None, None, None))
    if offset is None or payload + offset + struct.calcsize(layout) > end:
        raise MediaError("MP4 track header is invalid")
    (duration,) = struct.unpack(layout, data[payload + offset:payload + offset + struct.calcsize(layout)])
    return None if duration == unknown else duration


def _mp4(data):
    """Duration is the longest of the movie, track and media headers; any undefined one is rejected."""
    boxes = _boxes(data, 0, len(data))
    if boxes[0][0] != b"ftyp":
        return None
    if any(kind == b"moof" for kind, _, _ in boxes):
        raise MediaError("Fragmented MP4 is not supported")
    children = _boxes(data, *_only(boxes, b"moov"))
    if any(kind == b"mvex" for kind, _, _ in children):
        raise MediaError("Fragmented MP4 is not supported")
    movie_scale, movie = _header_duration(data, *_only(children, b"mvhd"), _TIME_HEADER)
    if not movie:
        raise MediaError("MP4 duration is zero or undefined")
    seconds = [movie / movie_scale]
    tracks = [(start, end) for kind, start, end in children if kind == b"trak"]
    if not tracks:
        raise MediaError("MP4 has no track")
    for start, end in tracks:
        parts = _boxes(data, start, end)
        track = _track_header_duration(data, *_only(parts, b"tkhd"))
        media_scale, media = _header_duration(data, *_only(_boxes(data, *_only(parts, b"mdia")), b"mdhd"),
                                              _TIME_HEADER)
        if track is None or media is None:
            raise MediaError("MP4 track duration is undefined")
        seconds += [track / movie_scale, media / media_scale]
    return MediaFacts("video/mp4", duration_seconds=max(seconds))
