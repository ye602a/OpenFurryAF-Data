"""Extract embedded JPEG previews without developing sensor data."""

from __future__ import annotations

import os
import re
import struct
from collections import deque
from collections.abc import Iterable, Iterator
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .errors import ImageIntegrityError, SchemaValidationError

RAW_EXTENSIONS = frozenset({
    ".nef", ".nrw", ".arw", ".cr2", ".cr3", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw",
})
DEFAULT_RAW_MIN_LONG_EDGE = 1280
ALLOWED_RAW_MIN_EDGE_MIN = 640
ALLOWED_RAW_MIN_EDGE_MAX = 4096

_MAX_BYTES = 256 * 1024 * 1024
_MAX_IFDS = 128
_MAX_CANDIDATES = 64
_SOI = b"\xff\xd8\xff"
# Skip stuffed bytes, fill bytes and restart markers inside entropy-coded scans.
_SCAN_END = re.compile(rb"\xff[^\x00\xff\xd0-\xd7]")
_TIFF_MAGIC = {b"II*\0", b"MM\0*", b"IIRO", b"IIRS", b"II\x55\0"}
_TIFF_TAGS = {0x0112, 0x014A, 0x8769, 0x0201, 0x0202, 0x0111, 0x0117}
_Preview = tuple[bytes, tuple[int, int], int, bool]


def _tiff_previews(data: bytes) -> tuple[int, dict[int, int]]:
    """Return IFD0 orientation and bounded JPEG offset -> exclusive limit pairs."""
    order = "<" if data[:2] == b"II" else ">"
    short = struct.Struct(order + "H")
    long = struct.Struct(order + "I")
    entry = struct.Struct(order + "HHI")
    root, = long.unpack_from(data, 4)
    pending = deque([root])
    visited = {root}
    previews: dict[int, int] = {}
    orientation = 1

    while pending:
        offset = pending.popleft()
        if not 8 <= offset <= len(data) - 2:
            continue
        count, = short.unpack_from(data, offset)
        end = offset + 2 + count * 12
        if count > 4096 or end + 4 > len(data):
            continue
        tags = {}
        for pos in range(offset + 2, end, 12):
            tag, kind, n = entry.unpack_from(data, pos)
            if tag not in _TIFF_TAGS or tag in tags or kind not in (3, 4, 13) or not 1 <= n <= 4096:
                continue
            # SHORT, LONG and IFD values fit inline up to four bytes total.
            fmt = "H" if kind == 3 else "I"
            length = n * (2 if kind == 3 else 4)
            start = pos + 8 if length <= 4 else long.unpack_from(data, pos + 8)[0]
            if start + length <= len(data):
                tags[tag] = struct.unpack_from(f"{order}{n}{fmt}", data, start)

        if offset == root:
            value = tags.get(0x0112, (1,))[0]
            if 1 <= value <= 8:
                orientation = value
        next_ifd, = long.unpack_from(data, end)
        for child in (next_ifd, *tags.get(0x014A, ()), *tags.get(0x8769, ())):
            if len(visited) >= _MAX_IFDS:
                break
            if child and child not in visited:
                visited.add(child)
                pending.append(child)

        for offsets, lengths in ((0x0201, 0x0202), (0x0111, 0x0117)):
            for start, size in zip(tags.get(offsets, ()), tags.get(lengths, ())):
                if size >= 4 and start + size <= len(data) and data.startswith(_SOI, start):
                    previews[start] = max(previews.get(start, 0), start + size)
                    if len(previews) >= _MAX_CANDIDATES:
                        return orientation, previews
    return orientation, previews


def _jpeg_end(data: bytes, start: int, limit: int) -> int | None:
    """Walk length-delimited JPEG segments, including multiple progressive scans."""
    if not 0 <= start < limit <= len(data) or not data.startswith(_SOI, start, limit):
        return None
    pos = start + 2
    for _ in range(16384):
        if pos + 2 > limit or data[pos] != 0xFF:
            return None
        marker = data[pos + 1]
        if marker == 0xFF:
            pos += 1
            continue
        pos += 2
        if marker == 0xD9:
            return pos
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            continue
        if marker in (0, 0xD8) or pos + 2 > limit:
            return None
        length, = struct.unpack_from(">H", data, pos)
        if length < 2 or pos + length > limit:
            return None
        pos += length
        if marker == 0xDA:
            match = _SCAN_END.search(data, pos, limit)
            if match is None:
                return None
            pos = match.start()
    return None


def _scan(data: bytes) -> Iterator[tuple[int, int]]:
    pos = 0
    for _ in range(_MAX_CANDIDATES):
        start = data.find(_SOI, pos)
        if start < 0:
            break
        end = _jpeg_end(data, start, len(data))
        if end is not None:
            yield start, end
            pos = end
        else:
            pos = start + 2


def _monochrome(image: Image.Image) -> bool:
    image.thumbnail((128, 128))
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    neutral = np.abs(np.diff(rgb, axis=2)).max(axis=2) <= 2
    return bool(neutral.mean() >= 0.995)


def _best_preview(data: bytes, ranges: Iterable[tuple[int, int]], orientation: int,
                  min_long_edge: int) -> _Preview | None:
    best = None
    best_area = 0
    for start, end in ranges:
        jpeg = data[start:end]
        try:
            with Image.open(BytesIO(jpeg), formats=["JPEG"]) as image:
                size = image.size
                area = image.width * image.height
                if (max(size) < min_long_edge or area <= best_area
                        or (Image.MAX_IMAGE_PIXELS is not None and area > Image.MAX_IMAGE_PIXELS)):
                    continue
                image.load()
                tag = image.getexif().get(274)
                effective = tag if type(tag) is int and 2 <= tag <= 8 else orientation
                best = jpeg, size, effective, _monochrome(image)
                best_area = area
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning,
                EOFError, IndexError, TypeError, OverflowError, struct.error):
            continue
    return best


def extract_raw_preview(
    path: Path, *, min_long_edge: int = DEFAULT_RAW_MIN_LONG_EDGE,
) -> tuple[bytes, tuple[int, int], int, bool]:
    """Return JPEG, unrotated size, effective EXIF orientation and grayscale flag."""
    if type(min_long_edge) is not int or not ALLOWED_RAW_MIN_EDGE_MIN <= min_long_edge <= ALLOWED_RAW_MIN_EDGE_MAX:
        raise SchemaValidationError("min_long_edge 必须是 640 至 4096 的整数。")
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if not 0 < size <= _MAX_BYTES:
            raise ImageIntegrityError("RAW 文件为空或超过 256 MiB 上限。")
        data = stream.read(size + 1)
        if len(data) != size:
            raise ImageIntegrityError("读取期间 RAW 文件大小发生变化。")

    preview = None
    orientation = 1
    suffix = path.suffix.lower()
    if suffix == ".raf":
        if len(data) >= 92 and data.startswith(b"FUJIFILMCCD-RAW"):
            start, length = struct.unpack_from(">II", data, 84)
            end = _jpeg_end(data, start, start + length)
            if end is not None:
                preview = _best_preview(data, [(start, end)], orientation, min_long_edge)
    elif suffix == ".cr3":
        preview = _best_preview(data, _scan(data), orientation, min_long_edge)
    elif suffix in RAW_EXTENSIONS and len(data) >= 8 and data[:4] in _TIFF_MAGIC:
        orientation, offsets = _tiff_previews(data)
        merged: dict[tuple[int, int], None] = {}
        for start, limit in offsets.items():
            end = _jpeg_end(data, start, limit)
            if end is not None:
                merged[(start, end)] = None
        for span in _scan(data):
            merged[span] = None
        preview = _best_preview(data, merged.keys(), orientation, min_long_edge)
    if preview is None:
        raise ImageIntegrityError(
            f"未找到有效的 RAW 内嵌 JPEG 预览或预览长边不足 {min_long_edge} px，拒绝低分辨率缩略图。"
        )
    return preview
