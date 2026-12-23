"""Shared data contracts, constants, portable path guards, and deterministic LF I/O."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any, Iterable

from .errors import PathSafetyError, SchemaValidationError

SCHEMA_VERSION = "0.1"

ALLOWED_CONSENT_TIERS = frozenset({"L1_dual_consent", "L2_public_scrubbed"})
ALLOWED_PRIVACY_STATUSES = frozenset({"unchecked", "no_bystander", "scrubbed"})
ALLOWED_SAMPLE_TYPES = frozenset({"positive", "hard_negative"})
ALLOWED_ORIENTATIONS = frozenset({"landscape", "portrait", "square"})
ALLOWED_CATEGORIES = frozenset({"body", "head", "eye"})
ALLOWED_REVIEW_STATUSES = frozenset({"unreviewed", "draft_auto", "approved", "rejected"})
ALLOWED_LABEL_SOURCES = frozenset({"manual", "imported", "auto_model"})
ALLOWED_SPLITS = frozenset({"train", "val", "community_eval"})

ALLOWED_NEG_CATEGORIES = frozenset(
    {
        "real_dog",
        "fluffy_dog",
        "cat_bear_wildlife",
        "human_and_animal",
        "human_or_cosplayer",
        "plush_or_mascot_doll",
        "furry_fabric_blanket",
        "sofa_indoor_clutter",
        "con_bg_or_anime_poster",
        "fursuit_non_head_part",
    }
)

ALLOWED_STYLE_TAGS = frozenset(
    {
        "kemono",
        "kig",
        "realistic",
        "western_toony",
        "dragon_avian_other",
        "mixed",
    }
)

ALLOWED_SCENE_TAGS = frozenset(
    {
        "studio_or_commission",
        "convention_indoor",
        "outdoor_natural",
        "action_motion",
        "low_light_stage",
        "multi_character_group",
        "closeup_portrait",
        "distant_wide",
    }
)

RE_IMAGE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{3,63}$")
RE_FILE_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,127}\.(jpg|png)$")
RE_SHA256 = re.compile(r"^[a-f0-9]{64}$")
RE_SHOOT_ID = re.compile(r"^shoot_[a-z0-9]{6,32}$")
RE_CONSENT_REF_HASH = re.compile(r"^[a-f0-9]{16,64}$")
RE_CLUSTER_ID = re.compile(r"^anon_c[0-9]{4,8}$")

WINDOWS_RESERVED_STEMS = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)

ALLOWED_MAX_EDGE_MIN = 1280
ALLOWED_MAX_EDGE_MAX = 2560
DEFAULT_MAX_EDGE = 2048


def validate_portable_filename(name: str, *, allow_extensions: frozenset[str] | None = None) -> str:
    """Ensure ``name`` is a single safe portable basename with no traversal or reserved names."""
    if not isinstance(name, str) or not name:
        raise PathSafetyError(
            "文件名不能为空。",
            hint="请使用仅包含小写字母、数字、下划线、连字符和点号的文件名。",
        )
    if "/" in name or "\\" in name or ".." in name or "\x00" in name:
        raise PathSafetyError(
            f"检测到非法路径或目录穿越字符: {name!r}",
            hint="仅允许单一匿名文件名，严禁包含路径分隔符或上级目录引用。",
        )
    if name.endswith((" ", ".")) or name.startswith("."):
        raise PathSafetyError(
            f"文件名不能以点号开头或以空格/点号结尾: {name!r}",
        )
    if any(ord(ch) < 32 or ord(ch) > 126 for ch in name):
        raise PathSafetyError(
            f"文件名包含非 ASCII 或控制字符（禁止保留中文或圈名）: {name!r}",
            hint="请通过 ofaf ingest 自动生成匿名便携文件名。",
        )
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise PathSafetyError(f"文件名包含不可移植的字符: {name!r}")
    stem = name.partition(".")[0].lower()
    if stem in WINDOWS_RESERVED_STEMS:
        raise PathSafetyError(f"文件名使用了系统保留设备名: {name!r}")
    if allow_extensions is not None:
        suffix = Path(name).suffix.lower()
        if suffix not in allow_extensions:
            raise PathSafetyError(
                f"文件后缀不受支持: {name!r}，允许集合: {sorted(allow_extensions)}"
            )
    return name


def check_output_dir(path: Path) -> None:
    """Reject redirected output roots, including Windows directory junctions."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if (not stat.S_ISDIR(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise PathSafetyError("输出目录不能为文件、符号链接或目录联接。")


def ensure_within_root(root: Path, candidate: Path) -> Path:
    """Verify ``candidate`` resolves inside ``root`` without symlink escape."""
    root_resolved = root.resolve()
    cand_resolved = candidate.resolve()
    try:
        cand_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise PathSafetyError(
            f"路径越界或存在符号链接逃逸: {candidate}",
            details={"root": str(root_resolved), "candidate": str(cand_resolved)},
        ) from exc
    return cand_resolved


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Deterministic UTF-8 JSON serializer rejecting NaN/Infinity."""
    if indent is None:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=indent, allow_nan=False)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` atomically via a same-directory temp file and os.replace."""
    check_output_dir(path.parent)
    if path.is_symlink():
        raise PathSafetyError("输出文件不得为符号链接。")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text_lf(path: Path, text: str) -> None:
    """Atomically write UTF-8 text strictly normalized to LF line endings."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    atomic_write_bytes(path, normalized.encode("utf-8"))


def write_jsonl_atomic(path: Path, records: Iterable[dict[str, Any]]) -> str:
    """Write deterministic LF JSONL atomically and return its SHA-256 hex digest."""
    lines = [canonical_json_dumps(rec) for rec in records]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    atomic_write_bytes(path, payload)
    return compute_sha256_bytes(payload)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL manifest file with strict per-line object parsing."""
    if not path.exists() or not path.is_file():
        raise SchemaValidationError(
            f"清单文件不存在: {path}",
            hint="请确认 --manifest 指向有效的 JSONL 文件。",
        )
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise SchemaValidationError("无法读取清单，请检查文件权限与 UTF-8 编码。") from exc
    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except ValueError as exc:
            raise SchemaValidationError(
                f"第 {line_no} 行 JSON 解析失败: {exc}",
                details={"path": str(path), "line": line_no},
            ) from exc
        if not isinstance(item, dict):
            raise SchemaValidationError(
                f"第 {line_no} 行必须是 JSON 对象。",
                details={"path": str(path), "line": line_no},
            )
        records.append(item)
    return records


def privacy_conflict(record: dict[str, Any]) -> bool:
    status = record.get("privacy_status")
    return status is not None and (status == "scrubbed") != (record.get("privacy_scrubbed") is True)


def l2_needs_review(record: dict[str, Any]) -> bool:
    return (record.get("consent_tier") == "L2_public_scrubbed"
            and record.get("privacy_scrubbed") is not True and record.get("privacy_status") != "no_bystander")


def exclude_rejected(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Select the same pool for packaging, splitting, auditing and training exports."""
    kept = [r for r in records if r.get("review_status") != "rejected"]
    return kept, len(records) - len(kept)


def atomic_stage_commit_dir(stage_dir: Path, target_dir: Path) -> None:
    """Commit a fully validated staging directory to ``target_dir`` without partial corruption.

    If ``target_dir`` exists, backs it up on the same volume, moves ``stage_dir`` in,
    and restores the backup if replacement fails.
    """
    parent = target_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Path | None = None
    if target_dir.exists():
        backup_dir = Path(tempfile.mkdtemp(prefix=f".{target_dir.name}.bak.", dir=str(parent)))
        # Remove empty placeholder so os.replace/rename can move target_dir onto backup_dir
        backup_dir.rmdir()
        os.replace(target_dir, backup_dir)
    try:
        os.replace(stage_dir, target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            os.replace(backup_dir, target_dir)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)


def infer_orientation(width: int, height: int) -> str:
    if width > height:
        return "landscape"
    if height > width:
        return "portrait"
    return "square"


def is_finite_number(value: Any) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def transform_bbox_for_exif_orientation(bbox_xyxy: list[float], exif_orientation: int) -> list[float]:
    """Map normalized sensor coordinates into the image produced by EXIF transpose."""
    if type(exif_orientation) is not int or not 1 <= exif_orientation <= 8:
        raise SchemaValidationError("EXIF 方向必须是 1 至 8 的整数。")
    if (not isinstance(bbox_xyxy, list) or len(bbox_xyxy) != 4
            or not all(is_finite_number(v) and 0 <= v <= 1 for v in bbox_xyxy)
            or bbox_xyxy[0] >= bbox_xyxy[2] or bbox_xyxy[1] >= bbox_xyxy[3]):
        raise SchemaValidationError("框必须是归一化且有序的四个有限坐标。")
    x1, y1, x2, y2 = bbox_xyxy
    if exif_orientation >= 5:
        x1, y1, x2, y2 = y1, x1, y2, x2
    if exif_orientation in (2, 3, 6, 7):
        x1, x2 = 1 - x2, 1 - x1
    if exif_orientation in (3, 4, 7, 8):
        y1, y2 = 1 - y2, 1 - y1
    return [x1, y1, x2, y2]


def load_bucket_policy(path: Path | None = None) -> dict[str, Any]:
    """Load bucket policy JSON from ``path`` or repository default template."""
    if path is None:
        package = Path(__file__).resolve().parent
        path = package / "schemas" / "bucket_policy.example.json"
        if not path.is_file():
            path = package.parents[1] / "schemas" / path.name
    if not path.exists() or not path.is_file():
        raise SchemaValidationError(f"配比策略文件不存在: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        canonical_json_dumps(data)  # Reject non-finite numbers even in optional sections.
    except (OSError, ValueError) as exc:
        raise SchemaValidationError(f"配比策略 JSON 读取失败: {exc}") from exc
    if not isinstance(data, dict):
        raise SchemaValidationError("配比策略根节点必须是 JSON 对象。")
    for key in ("annotation_integrity", "effective_ratio_bounds", "identity_dedup",
                "orientation_bounds", "style_max_effective_share", "hard_negative_coverage"):
        if key in data and not isinstance(data[key], dict):
            raise SchemaValidationError(f"配比策略 {key} 必须是 JSON 对象。")
    return data
