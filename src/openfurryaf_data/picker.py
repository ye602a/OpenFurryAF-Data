"""In-place pre-ingest photo picker index and local-only disk thumbnail cache.

Privacy & performance guarantees:
- Originals are NEVER copied, moved, or modified.
- Thumbnail cache lives exclusively in the local OS cache directory (never inside batch
  outputs, manifests, or submission .tar archives) and can be cleared in one click.
- Folder indexing uses os.scandir without following symlinks or reparse points and supports
  16,000+ RAW/JPG photo libraries with paginated grid queries and ~5ms seek-based RAW thumbs.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import stat
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import atomic_write_bytes, check_output_dir
from .errors import ImageIntegrityError, PathSafetyError, SchemaValidationError
from .ingest import _EXTENSIONS, _selected_source
from .raw_preview import RAW_EXTENSIONS, extract_fast_thumbnail

_PICKER_SCAN_LIMIT = 100_000
_MAX_CACHE_BYTES = 512 * 1024 * 1024  # 512 MiB local thumb cache cap
_PRUNE_INTERVAL = 200
_MAX_PAGE_SIZE = 200
_CACHE_LOCK = threading.Lock()
_cache_generation = 0


def _cache_entries(root: Path):
    """Only manage files created by _cache_file. Never recurse into unrelated folders."""
    if not root.is_dir():
        return
    for shard in root.iterdir():
        if not re.fullmatch("[0-9a-f]{2}", shard.name):
            continue
        try:
            check_output_dir(shard)
            for path in shard.iterdir():
                if not re.fullmatch(shard.name + r"[0-9a-f]{38}\.jpg", path.name):
                    continue
                try:
                    info = path.lstat()
                except OSError:
                    continue
                if (stat.S_ISREG(info.st_mode)
                        and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                    yield path, info
        except (OSError, PathSafetyError):
            continue


def default_thumb_cache_dir() -> Path:
    override = os.environ.get("OFAF_THUMB_CACHE_DIR")
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "OpenFurryAF" / "thumb_cache"
    base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "openfurryaf" / "thumb_cache"


@dataclass(frozen=True)
class _PickerItem:
    item_id: int
    abs_path: Path
    rel_path: str
    rel_dir: str
    name: str
    is_raw: bool
    ext: str
    size_bytes: int
    mtime_ns: int


class PickerSession:
    """In-memory index of a local photo root with bounded disk thumbnail cache."""

    def __init__(self, root: Path, *, cache_dir: Path | None = None, include_raw: bool = True) -> None:
        if not root.is_dir():
            raise SchemaValidationError("原片目录不存在或不是文件夹。")
        check_output_dir(root)
        self.root = root.resolve()
        self.session_id = secrets.token_hex(8)
        self.include_raw = bool(include_raw)
        cache = cache_dir or default_thumb_cache_dir()
        check_output_dir(cache)
        self.cache_dir = cache.resolve()
        if self.cache_dir.is_relative_to(self.root):
            raise PathSafetyError("缩略图缓存目录不能位于原片目录内。")
        self._writes_since_prune = 0
        self.truncated = False
        self.items: list[_PickerItem] = []
        self.folders: list[dict[str, Any]] = []
        self._build_index()

    def _build_index(self) -> None:
        raw_items: list[tuple[str, str, str, Path, bool, str, int, int]] = []
        direct_counts: dict[str, list[int]] = {"": [0, 0]}  # rel_dir -> [std, raw]
        all_dirs: set[str] = {""}
        seen = 0
        stack: list[tuple[Path, str]] = [(self.root, "")]

        while stack:
            current_dir, rel_dir = stack.pop()
            try:
                it = os.scandir(current_dir)
            except OSError:
                continue
            with it:
                for entry in it:
                    if seen >= _PICKER_SCAN_LIMIT:
                        self.truncated = True
                        stack.clear()
                        break
                    seen += 1
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            info = entry.stat(follow_symlinks=False)
                            if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                                continue
                            child_rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
                            all_dirs.add(child_rel)
                            direct_counts.setdefault(child_rel, [0, 0])
                            stack.append((Path(entry.path), child_rel))
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        ext = Path(entry.name).suffix.lower()
                        is_raw = ext in RAW_EXTENSIONS
                        if is_raw and not self.include_raw:
                            continue
                        if not is_raw and ext not in _EXTENSIONS:
                            continue
                        st = entry.stat(follow_symlinks=False)
                        if getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                            continue
                        rel_path = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
                        raw_items.append((
                            rel_path, rel_dir, entry.name, Path(entry.path),
                            is_raw, ext, int(st.st_size), int(st.st_mtime_ns),
                        ))
                        bucket = direct_counts.setdefault(rel_dir, [0, 0])
                        bucket[1 if is_raw else 0] += 1
                    except OSError:
                        continue

        # Sort deterministically identical to ingest._candidates
        raw_items.sort(key=lambda row: (row[0].casefold(), row[0]))
        self.items = [
            _PickerItem(
                item_id=idx, abs_path=row[3], rel_path=row[0], rel_dir=row[1],
                name=row[2], is_raw=row[4], ext=row[5], size_bytes=row[6], mtime_ns=row[7],
            )
            for idx, row in enumerate(raw_items)
        ]

        # Aggregate recursive counts per folder
        total_counts: dict[str, list[int]] = {d: [0, 0] for d in all_dirs}
        for d, (std_n, raw_n) in direct_counts.items():
            cur = d
            while True:
                acc = total_counts.setdefault(cur, [0, 0])
                acc[0] += std_n
                acc[1] += raw_n
                if not cur:
                    break
                cur = cur.rpartition("/")[0]

        folders: list[dict[str, Any]] = []
        for d in sorted(all_dirs, key=lambda s: ("" if s == "" else s.casefold(), s)):
            t_std, t_raw = total_counts.get(d, [0, 0])
            if d != "" and (t_std + t_raw) == 0:
                continue
            d_std, d_raw = direct_counts.get(d, [0, 0])
            depth = 0 if d == "" else d.count("/") + 1
            folders.append({
                "rel_dir": d,
                "name": self.root.name if d == "" else d.rpartition("/")[2],
                "depth": depth,
                "direct_standard": d_std,
                "direct_raw": d_raw,
                "total_standard": t_std,
                "total_raw": t_raw,
                "total_count": t_std + t_raw,
            })
        self.folders = folders

    def summary(self) -> dict[str, Any]:
        std_n = sum(1 for item in self.items if not item.is_raw)
        raw_n = len(self.items) - std_n
        folder_index = {f["rel_dir"]: i for i, f in enumerate(self.folders)}
        return {
            "ok": True,
            "session_id": self.session_id,
            "root": str(self.root),
            "total_count": len(self.items),
            "standard_count": std_n,
            "raw_count": raw_n,
            "truncated": self.truncated,
            "folders": self.folders,
            "item_folder_idx": [folder_index.get(it.rel_dir, 0) for it in self.items],
            "cache_dir": str(self.cache_dir),
        }

    def _filter_items(self, *, folder: str, include_subfolders: bool, kind: str) -> list[_PickerItem]:
        if kind not in ("all", "raw", "standard"):
            raise SchemaValidationError("筛选类型仅支持 all、raw 或 standard。")
        prefix = f"{folder}/" if folder else ""
        matched: list[_PickerItem] = []
        for item in self.items:
            if kind == "raw" and not item.is_raw:
                continue
            if kind == "standard" and item.is_raw:
                continue
            if folder:
                if include_subfolders:
                    if item.rel_dir != folder and not item.rel_dir.startswith(prefix):
                        continue
                elif item.rel_dir != folder:
                    continue
            elif not include_subfolders and item.rel_dir != "":
                continue
            matched.append(item)
        return matched

    def query_page(
        self, *, folder: str = "", include_subfolders: bool = True, kind: str = "all",
        page: int = 1, page_size: int = 80, filter_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        if type(page) is not int or page < 1:
            raise SchemaValidationError("page 必须为正整数。")
        if type(page_size) is not int or not 1 <= page_size <= _MAX_PAGE_SIZE:
            raise SchemaValidationError(f"page_size 必须在 1 至 {_MAX_PAGE_SIZE} 之间。")
        matched = self._filter_items(folder=folder, include_subfolders=include_subfolders, kind=kind)
        if filter_ids is not None:
            if not isinstance(filter_ids, list) or any(
                type(i) is not int or not 0 <= i < len(self.items) for i in filter_ids
            ):
                raise SchemaValidationError("筛选编号无效，请重新扫描选片。")
            allowed = set(filter_ids)
            matched = [item for item in matched if item.item_id in allowed]
        total = len(matched)
        total_pages = max(1, (total + page_size - 1) // page_size)
        clamped_page = min(page, total_pages)
        start = (clamped_page - 1) * page_size
        slice_items = matched[start : start + page_size]
        return {
            "ok": True,
            "session_id": self.session_id,
            "folder": folder,
            "include_subfolders": include_subfolders,
            "kind": kind,
            "page": clamped_page,
            "page_size": page_size,
            "total": total,
            "total_pages": total_pages,
            "matched_ids": [it.item_id for it in matched],
            "items": [
                {
                    "id": it.item_id,
                    "rel_dir": it.rel_dir,
                    "name": it.name,
                    "is_raw": it.is_raw,
                    "ext": it.ext,
                    "size_bytes": it.size_bytes,
                }
                for it in slice_items
            ],
        }

    def resolve_selected_paths(self, item_ids: list[int]) -> list[Path]:
        if not isinstance(item_ids, list) or not item_ids:
            raise SchemaValidationError("请至少勾选 1 张原片再入库。")
        total = len(self.items)
        resolved: list[Path] = []
        seen: set[int] = set()
        for raw_id in item_ids:
            if type(raw_id) is not int or not 0 <= raw_id < total:
                raise SchemaValidationError("已选原片编号无效，请重新扫描选片。")
            if raw_id in seen:
                continue
            seen.add(raw_id)
            item = self.items[raw_id]
            resolved.append(self._source_path(item))
        return resolved

    def _source_path(self, item: _PickerItem) -> Path:
        path = _selected_source(self.root, item.abs_path)
        try:
            info = path.stat()
        except OSError as exc:
            raise PathSafetyError("原片已不可用，请重新扫描。") from exc
        if (info.st_size, info.st_mtime_ns) != (item.size_bytes, item.mtime_ns):
            raise PathSafetyError("原片已变更，请重新扫描后再选片。")
        return path

    def _cache_file(self, item: _PickerItem, *, preview: bool) -> Path:
        bucket = "p1440" if preview else "t360"
        digest = hashlib.sha1(
            f"{item.abs_path.as_posix()}|{item.size_bytes}|{item.mtime_ns}|{bucket}".encode("utf-8")
        ).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.jpg"

    def _prune_cache_locked(self) -> None:
        if not self.cache_dir.is_dir():
            return
        entries: list[tuple[float, int, Path]] = []
        total_size = 0
        for p, st in _cache_entries(self.cache_dir):
            total_size += st.st_size
            entries.append((st.st_mtime, st.st_size, p))
        if total_size <= _MAX_CACHE_BYTES:
            return
        entries.sort(key=lambda e: e[0])
        target = int(_MAX_CACHE_BYTES * 0.75)
        for _, sz, p in entries:
            if total_size <= target:
                break
            try:
                p.unlink()
                total_size -= sz
            except OSError:
                continue

    def get_thumbnail_bytes(self, item_id: int, *, preview: bool = False) -> bytes:
        if type(item_id) is not int or not 0 <= item_id < len(self.items):
            raise SchemaValidationError("缩略图编号无效。")
        item = self.items[item_id]
        safe_path = self._source_path(item)
        cache_path = self._cache_file(item, preview=preview)
        with _CACHE_LOCK:
            generation = _cache_generation
            check_output_dir(self.cache_dir)
            check_output_dir(cache_path.parent)
            if cache_path.is_symlink():
                raise PathSafetyError("缩略图缓存不能为链接。")
            try:
                if cache_path.is_file():
                    return cache_path.read_bytes()
            except OSError:
                pass
        try:
            payload = extract_fast_thumbnail(
                safe_path,
                max_edge=1440 if preview else 360,
                quality=84 if preview else 78,
            )
        except Exception as exc:
            raise ImageIntegrityError(f"无法生成缩略图：{item.name}") from exc
        with _CACHE_LOCK:
            if generation != _cache_generation:
                return payload
            try:
                check_output_dir(self.cache_dir)
                check_output_dir(cache_path.parent)
                if cache_path.is_file():
                    return payload
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(cache_path, payload)
                self._writes_since_prune += 1
                if self._writes_since_prune >= _PRUNE_INTERVAL:
                    self._writes_since_prune = 0
                    self._prune_cache_locked()
            except OSError:
                pass
        return payload


def clear_thumb_cache(cache_dir: Path | None = None) -> dict[str, Any]:
    global _cache_generation
    target = cache_dir or default_thumb_cache_dir()
    removed = 0
    freed = 0
    with _CACHE_LOCK:
        check_output_dir(target)
        target = target.resolve()
        _cache_generation += 1
        for p, info in _cache_entries(target):
            try:
                sz = info.st_size
                p.unlink()
                removed += 1
                freed += sz
            except OSError:
                continue
    return {"ok": True, "cache_dir": str(target), "removed_files": removed, "freed_bytes": freed}
