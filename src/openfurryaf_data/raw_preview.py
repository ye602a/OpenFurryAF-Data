"""Extract embedded JPEG previews without developing sensor data.

Performance-first clean-room implementation:
- Uses seek-based TIFF IFD parsing so full-resolution RAW files (40–100 MB NEF/ARW/DNG/ORF/RW2)
  only read tiny IFD headers + the winning embedded JPEG slice instead of loading the entire
  sensor payload into RAM.
- Skips full-file byte scanning once TIFF IFDs already locate a preview at or above
  _FAST_ENOUGH_LONG_EDGE (2560 px), while still falling back to unindexed MakerNote scanning
  when IFDs only advertise small previews.
- Evaluates candidate JPEG dimensions via header parsing before decoding pixels, and uses
  libjpeg DCT draft decoding for fast monochrome checks and 16k-RAW browsing thumbnails.
"""

from __future__ import annotations

import os
import re
import struct
from collections import deque
from collections.abc import Iterable, Iterator
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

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
_FAST_ENOUGH_LONG_EDGE = 2560
_THUMB_FALLBACK_SCAN_BYTES = 8 * 1024 * 1024
_SOI = b"\xff\xd8\xff"
# Skip stuffed bytes, fill bytes and restart markers inside entropy-coded scans.
_SCAN_END = re.compile(rb"\xff[^\x00\xff\xd0-\xd7]")
_TIFF_MAGIC = {b"II*\0", b"MM\0*", b"IIRO", b"IIRS", b"II\x55\0"}
_TIFF_TAGS = {0x0112, 0x014A, 0x8769, 0x0201, 0x0202, 0x0111, 0x0117}
_Preview = tuple[bytes, tuple[int, int], int, bool]


def _read_exact_at(stream, offset: int, length: int, file_size: int) -> bytes:
    if offset < 0 or length < 0 or offset + length > file_size:
        return b""
    stream.seek(offset)
    return stream.read(length)


def _tiff_previews_stream(stream, file_size: int) -> tuple[int, dict[int, int]]:
    """Seek-based TIFF IFD walk returning IFD0 orientation and JPEG (offset -> limit) pairs."""
    header = _read_exact_at(stream, 0, 8, file_size)
    if len(header) < 8 or header[:4] not in _TIFF_MAGIC:
        return 1, {}
    order = "<" if header[:2] == b"II" else ">"
    short = struct.Struct(order + "H")
    long = struct.Struct(order + "I")
    entry = struct.Struct(order + "HHI")
    root, = long.unpack_from(header, 4)
    pending = deque([root])
    visited = {root}
    previews: dict[int, int] = {}
    orientation = 1

    while pending:
        offset = pending.popleft()
        if not 8 <= offset <= file_size - 2:
            continue
        raw_count = _read_exact_at(stream, offset, 2, file_size)
        if len(raw_count) < 2:
            continue
        count, = short.unpack_from(raw_count, 0)
        if count > 4096 or offset + 2 + count * 12 + 4 > file_size:
            continue
        ifd_bytes = _read_exact_at(stream, offset + 2, count * 12 + 4, file_size)
        if len(ifd_bytes) < count * 12 + 4:
            continue
        tags: dict[int, tuple[int, ...]] = {}
        for idx in range(count):
            pos = idx * 12
            tag, kind, n = entry.unpack_from(ifd_bytes, pos)
            if tag not in _TIFF_TAGS or tag in tags or kind not in (3, 4, 13) or not 1 <= n <= 4096:
                continue
            fmt = "H" if kind == 3 else "I"
            length = n * (2 if kind == 3 else 4)
            if length <= 4:
                tags[tag] = struct.unpack_from(f"{order}{n}{fmt}", ifd_bytes, pos + 8)
            else:
                val_off, = long.unpack_from(ifd_bytes, pos + 8)
                val_bytes = _read_exact_at(stream, val_off, length, file_size)
                if len(val_bytes) == length:
                    tags[tag] = struct.unpack_from(f"{order}{n}{fmt}", val_bytes, 0)

        if offset == root:
            value = tags.get(0x0112, (1,))[0]
            if 1 <= value <= 8:
                orientation = value
        next_ifd, = long.unpack_from(ifd_bytes, count * 12)
        for child in (next_ifd, *tags.get(0x014A, ()), *tags.get(0x8769, ())):
            if len(visited) >= _MAX_IFDS:
                break
            if child and child not in visited:
                visited.add(child)
                pending.append(child)

        for offsets, lengths in ((0x0201, 0x0202), (0x0111, 0x0117)):
            for start, size in zip(tags.get(offsets, ()), tags.get(lengths, ())):
                if size >= 4 and start + size <= file_size:
                    magic = _read_exact_at(stream, start, 3, file_size)
                    if magic == _SOI:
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


def is_monochrome_image(image: Image.Image) -> bool:
    """Fast grayscale check on a tiny downsampled copy (never mutates caller's image)."""
    thumb = image.copy()
    thumb.thumbnail((128, 128))
    rgb = np.asarray(thumb.convert("RGB"), dtype=np.int16)
    neutral = np.abs(np.diff(rgb, axis=2)).max(axis=2) <= 2
    return bool(neutral.mean() >= 0.995)


def _monochrome(image: Image.Image) -> bool:
    return is_monochrome_image(image)


def _probe_jpeg_candidate(
    jpeg: bytes, orientation: int, min_long_edge: int, *, check_monochrome: bool = True,
) -> _Preview | None:
    """Header-check first; only decode pixels (via fast DCT draft) after passing size bounds."""
    try:
        with Image.open(BytesIO(jpeg), formats=["JPEG"]) as image:
            size = image.size
            area = image.width * image.height
            if (max(size) < min_long_edge
                    or (Image.MAX_IMAGE_PIXELS is not None and area > Image.MAX_IMAGE_PIXELS)):
                return None
            tag = image.getexif().get(274)
            effective = tag if type(tag) is int and 2 <= tag <= 8 else orientation
            if check_monochrome:
                # DCT 1/8 draft decode validates entropy stream & monochrome in ~2ms instead of full 45MP decode.
                image.draft("RGB", (512, 512))
                image.load()
                mono = _monochrome(image)
            else:
                mono = False
            return jpeg, size, effective, mono
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning,
            EOFError, IndexError, TypeError, OverflowError, struct.error):
        return None


def _best_preview(
    jpegs: Iterable[bytes], orientation: int, min_long_edge: int, *, check_monochrome: bool = True,
) -> _Preview | None:
    """Rank candidates by header area first, then decode only the largest valid candidate."""
    sized: list[tuple[int, bytes]] = []
    for jpeg in jpegs:
        try:
            with Image.open(BytesIO(jpeg), formats=["JPEG"]) as image:
                size = image.size
                area = image.width * image.height
                if (max(size) < min_long_edge
                        or (Image.MAX_IMAGE_PIXELS is not None and area > Image.MAX_IMAGE_PIXELS)):
                    continue
                sized.append((area, jpeg))
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning,
                EOFError, IndexError, TypeError, OverflowError, struct.error):
            continue
    sized.sort(key=lambda item: item[0], reverse=True)
    for _, jpeg in sized:
        winner = _probe_jpeg_candidate(jpeg, orientation, min_long_edge, check_monochrome=check_monochrome)
        if winner is not None:
            return winner
    return None


def _read_bounded_jpegs(stream, offsets: dict[int, int], file_size: int) -> list[bytes]:
    results: list[bytes] = []
    for start, limit in offsets.items():
        if limit <= start or limit > file_size:
            continue
        chunk = _read_exact_at(stream, start, limit - start, file_size)
        if not chunk:
            continue
        end = _jpeg_end(chunk, 0, len(chunk))
        if end is not None:
            results.append(chunk[:end])
    return results


def _read_full_raw(stream, file_size: int) -> bytes:
    stream.seek(0)
    data = stream.read(file_size + 1)
    if len(data) != file_size:
        raise ImageIntegrityError("读取期间 RAW 文件大小发生变化。")
    return data


def _extract_raw_impl(
    path: Path, *, min_long_edge: int, check_monochrome: bool,
) -> tuple[bytes, tuple[int, int], int, bool]:
    if type(min_long_edge) is not int or not ALLOWED_RAW_MIN_EDGE_MIN <= min_long_edge <= ALLOWED_RAW_MIN_EDGE_MAX:
        raise SchemaValidationError("min_long_edge 必须是 640 至 4096 的整数。")
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if not 0 < size <= _MAX_BYTES:
            raise ImageIntegrityError("RAW 文件为空或超过 256 MiB 上限。")

        preview: _Preview | None = None
        orientation = 1
        suffix = path.suffix.lower()

        if suffix == ".raf":
            head = _read_exact_at(stream, 0, 92, size)
            if len(head) >= 92 and head.startswith(b"FUJIFILMCCD-RAW"):
                start, length = struct.unpack_from(">II", head, 84)
                if start + length <= size and length >= 4:
                    chunk = _read_exact_at(stream, start, length, size)
                    end = _jpeg_end(chunk, 0, len(chunk))
                    if end is not None:
                        preview = _best_preview([chunk[:end]], orientation, min_long_edge,
                                                check_monochrome=check_monochrome)
        elif suffix == ".cr3":
            data = _read_full_raw(stream, size)
            preview = _best_preview((data[s:e] for s, e in _scan(data)), orientation, min_long_edge,
                                    check_monochrome=check_monochrome)
        elif suffix in RAW_EXTENSIONS:
            head4 = _read_exact_at(stream, 0, 4, size)
            if head4 in _TIFF_MAGIC:
                orientation, offsets = _tiff_previews_stream(stream, size)
                ifd_jpegs = _read_bounded_jpegs(stream, offsets, size)
                ifd_best = _best_preview(ifd_jpegs, orientation, min_long_edge,
                                         check_monochrome=check_monochrome)
                fast_threshold = max(_FAST_ENOUGH_LONG_EDGE, min_long_edge)
                if ifd_best is not None and max(ifd_best[1]) >= fast_threshold:
                    preview = ifd_best
                else:
                    # Fallback scan for unindexed MakerNote previews (e.g. when IFD only holds <=1600px preview).
                    data = _read_full_raw(stream, size)
                    candidates = list(ifd_jpegs)
                    seen_spans = set(offsets.keys())
                    for s, e in _scan(data):
                        if s not in seen_spans:
                            candidates.append(data[s:e])
                    preview = _best_preview(candidates, orientation, min_long_edge,
                                            check_monochrome=check_monochrome)

    if preview is None:
        raise ImageIntegrityError(
            f"未找到有效的 RAW 内嵌 JPEG 预览或预览长边不足 {min_long_edge} px，拒绝低分辨率缩略图。"
        )
    return preview


def extract_raw_preview(
    path: Path, *, min_long_edge: int = DEFAULT_RAW_MIN_LONG_EDGE,
) -> tuple[bytes, tuple[int, int], int, bool]:
    """Return JPEG, unrotated size, effective EXIF orientation and grayscale flag."""
    return _extract_raw_impl(path, min_long_edge=min_long_edge, check_monochrome=True)


def extract_raw_preview_unchecked_mono(
    path: Path, *, min_long_edge: int = DEFAULT_RAW_MIN_LONG_EDGE,
) -> tuple[bytes, tuple[int, int], int]:
    """Fast path for ingest _scrub: avoids decoding JPEG twice (caller checks monochrome after single decode)."""
    jpeg, raw_size, orientation, _ = _extract_raw_impl(path, min_long_edge=min_long_edge, check_monochrome=False)
    return jpeg, raw_size, orientation


def _apply_orientation(image: Image.Image, orientation: int) -> Image.Image:
    method = {
        2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }.get(orientation)
    return image.transpose(method) if method is not None else image


def extract_fast_thumbnail(path: Path, *, max_edge: int = 360, quality: int = 78) -> bytes:
    """Extract an EXIF-oriented JPEG thumbnail for fast browsing of 16k+ RAW/JPG folders.

    For TIFF-based RAW files (NEF/ARW/DNG/ORF/RW2/CR2/PEF/SRW), seeks directly to the smallest
    embedded JPEG >= max_edge (typically 30–300 KB) instead of reading 60 MB sensor data.
    """
    suffix = path.suffix.lower()
    is_raw = suffix in RAW_EXTENSIONS
    if not is_raw:
        with Image.open(path) as img:
            if img.format == "JPEG" and max(img.size) > max_edge * 2:
                img.draft("RGB", (max_edge * 2, max_edge * 2))
            img.load()
            oriented = ImageOps.exif_transpose(img)
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                rgb = Image.new("RGB", rgba.size, (128, 128, 128))
                rgb.paste(rgba, mask=rgba.getchannel("A"))
            else:
                rgb = oriented.convert("RGB")
            rgb.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
            rgb.info.clear()
            buf = BytesIO()
            rgb.save(buf, format="JPEG", quality=quality)
            return buf.getvalue()

    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if not 0 < size <= _MAX_BYTES:
            raise ImageIntegrityError("RAW 文件为空或超过 256 MiB 上限。")
        orientation = 1
        jpegs: list[bytes] = []
        if suffix == ".raf":
            head = _read_exact_at(stream, 0, 92, size)
            if len(head) >= 92 and head.startswith(b"FUJIFILMCCD-RAW"):
                start, length = struct.unpack_from(">II", head, 84)
                if start + length <= size and length >= 4:
                    chunk = _read_exact_at(stream, start, length, size)
                    end = _jpeg_end(chunk, 0, len(chunk))
                    if end is not None:
                        jpegs.append(chunk[:end])
        else:
            head4 = _read_exact_at(stream, 0, 4, size)
            if head4 in _TIFF_MAGIC:
                orientation, offsets = _tiff_previews_stream(stream, size)
                jpegs = _read_bounded_jpegs(stream, offsets, size)
            if not jpegs:
                # Bounded prefix scan first for CR3 / MakerNote previews (avoids reading 60MB sensor data).
                prefix = _read_exact_at(stream, 0, min(size, _THUMB_FALLBACK_SCAN_BYTES), size)
                jpegs = [prefix[s:e] for s, e in _scan(prefix)]
                if not jpegs and size > _THUMB_FALLBACK_SCAN_BYTES:
                    data = _read_full_raw(stream, size)
                    jpegs = [data[s:e] for s, e in _scan(data)]

    # Pick the smallest candidate that is >= max_edge (fastest decode), else the largest available.
    candidates: list[tuple[int, bytes]] = []
    for raw_jpg in jpegs:
        try:
            with Image.open(BytesIO(raw_jpg), formats=["JPEG"]) as probe:
                candidates.append((max(probe.size), raw_jpg))
        except (OSError, ValueError, SyntaxError, EOFError):
            continue
    if not candidates:
        raise ImageIntegrityError("未找到可用的 RAW 缩略图预览。")
    big_enough = [c for c in candidates if c[0] >= max_edge]
    chosen = min(big_enough, key=lambda c: c[0])[1] if big_enough else max(candidates, key=lambda c: c[0])[1]

    with Image.open(BytesIO(chosen), formats=["JPEG"]) as img:
        tag = img.getexif().get(274)
        effective = tag if type(tag) is int and 2 <= tag <= 8 else orientation
        if max(img.size) > max_edge * 2:
            img.draft("RGB", (max_edge * 2, max_edge * 2))
        img.load()
        rgb = _apply_orientation(img, effective).convert("RGB")
        rgb.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
        rgb.info.clear()
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()
