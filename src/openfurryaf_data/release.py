"""Controlled Tier-2 release sealing with per-recipient forensic watermarks."""

from __future__ import annotations

import json
import os
import re
import tarfile
import tempfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

from .contracts import (
    atomic_write_bytes,
    atomic_write_text_lf,
    canonical_json_dumps,
    compute_sha256_bytes,
    ensure_within_root,
    read_jsonl,
    validate_portable_filename,
    write_jsonl_atomic,
)
from .errors import PathSafetyError, PolicyViolationError, SchemaValidationError
from .linter import lint_manifest
from .watermark import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_STRENGTH,
    WATERMARK_VERSION,
    derive_watermark_id,
    embed_watermark_bytes,
    extract_watermark_file,
    validate_secret_key,
)

RE_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,47}$")


def _validate_token(name: str, value: str) -> str:
    if not isinstance(value, str) or not RE_SAFE_TOKEN.fullmatch(value):
        raise SchemaValidationError(
            f"{name} 仅允许 2–48 位字母、数字、点、下划线或连字符，且须以字母或数字开头。",
        )
    return value


def resolve_secret_key(secret_key: str | None = None, secret_key_env: str = "OFAF_WATERMARK_KEY") -> str:
    raw = secret_key if secret_key is not None else os.environ.get(secret_key_env)
    return validate_secret_key(raw)


def _build_release_notice(
    *,
    release_id: str,
    recipient: str,
    issued_at_utc: str,
    image_count: int,
    shoot_ids: list[str],
) -> str:
    return (
        "OpenFurryAF-Data 受控共建快照签发说明（Tier 2 Controlled Snapshot）\n"
        "================================================================\n\n"
        f"- 快照版本（release_id）: {release_id}\n"
        f"- 指定接收者（recipient）: {recipient}\n"
        f"- 签发时间（UTC）: {issued_at_utc}\n"
        f"- 包含图片数: {image_count}\n"
        f"- 包含匿名场次（shoot_id）: {', '.join(shoot_ids)}\n\n"
        "请务必遵守《受控使用轻承诺》四条底线：\n"
        "1. 仅限接收者本人用于非生成式相机自动对焦（AF）目标框检测训练与评测；\n"
        "2. 严禁向任何第三方转发、二次分发或上传至公开仓库/公开网盘；\n"
        "3. 严禁用于任何生成式 AI（绘画、炼丹、换脸、图生图/视频）或毛主身份识别库；\n"
        "4. 收到维护者关于某个 shoot_id 的毛主撤回通知后，须在 7 日内销毁本快照并切换至新版本。\n\n"
        "【透明溯源告知】\n"
        "本受控快照中的全部训练级图片均已嵌入面向本接收者唯一签发的不可见频域溯源指纹，\n"
        "不影响目标检测框坐标与模型训练，仅用于发生非授权外泄时的版本与分发源追溯。\n"
    )


def _add_tar_bytes(tar: tarfile.TarFile, arcname: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(payload)
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = 0o444
    tar.addfile(info, BytesIO(payload))


def _append_ledger_entry(ledger_path: Path, entry: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    existing = ""
    if ledger_path.exists():
        if not ledger_path.is_file():
            raise PathSafetyError(f"分发台账路径不是普通文件: {ledger_path}")
        existing = ledger_path.read_text(encoding="utf-8")
        if existing and not existing.endswith("\n"):
            existing += "\n"
    line = canonical_json_dumps(entry) + "\n"
    atomic_write_text_lf(ledger_path, existing + line)


def seal_release(
    manifest_path: Path,
    *,
    images_dir: Path,
    output_tar_path: Path,
    release_id: str,
    recipient: str,
    ledger_path: Path,
    secret_key: str,
    policy_path: Path | None = None,
    strength: float = DEFAULT_STRENGTH,
    jpeg_quality: int = 92,
    strict_reviewed: bool = True,
    strict_l2_scrubbed: bool = True,
    nonce: str | None = None,
) -> dict[str, Any]:
    """Validate, watermark, and atomically seal a read-only Tier-2 release tarball."""
    _validate_token("release_id", release_id)
    _validate_token("recipient", recipient)
    key = validate_secret_key(secret_key)

    if output_tar_path.suffix.lower() != ".tar":
        raise SchemaValidationError("输出文件必须以 .tar 结尾。")
    if output_tar_path.exists() and output_tar_path.is_dir():
        raise PathSafetyError("输出路径指向已有目录，请指定 .tar 文件路径。")
    if not images_dir.is_dir():
        raise SchemaValidationError(f"图片目录不存在: {images_dir}")

    all_records = read_jsonl(manifest_path)
    active_records = [rec for rec in all_records if rec.get("review_status") != "rejected"]
    excluded_rejected = len(all_records) - len(active_records)
    if not active_records:
        raise SchemaValidationError(
            "清单中没有可签发的有效记录（全部被退回或为空）。",
            hint="请先完成审核，确保至少有一条非 rejected 记录。",
        )

    issued_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    effective_nonce = nonce if nonce is not None else issued_at_utc
    watermark_id = derive_watermark_id(key, release_id=release_id, recipient=recipient, nonce=effective_nonce)

    with tempfile.TemporaryDirectory(prefix="ofaf_seal_") as tmp_name:
        tmp_dir = Path(tmp_name)
        active_manifest = tmp_dir / "active_manifest.jsonl"
        write_jsonl_atomic(active_manifest, active_records)

        lint_res = lint_manifest(
            active_manifest,
            images_dir=images_dir,
            policy_path=policy_path,
            require_positive_annotations=True,
            strict_l2_scrubbed=strict_l2_scrubbed,
            require_reviewed=strict_reviewed,
        )
        if not lint_res["ok"]:
            raise SchemaValidationError(
                f"签发前体检未通过（共 {lint_res['error_count']} 项错误），已中止签发。",
                hint="请先修复未审核（draft_auto/unreviewed）、未复核 L2 或几何标注错误后再执行 seal-release。",
                details={"errors": lint_res["errors"][:20], "error_count": lint_res["error_count"]},
            )

        sealed_records: list[dict[str, Any]] = []
        sealed_files: list[tuple[str, bytes]] = []
        psnrs: list[float] = []
        shoot_ids = sorted({str(rec["shoot_id"]) for rec in active_records})

        for rec in active_records:
            file_name = validate_portable_filename(rec["file_name"], allow_extensions=frozenset({".jpg", ".png"}))
            src_img = ensure_within_root(images_dir, images_dir / file_name)
            wm_bytes, width, height, psnr = embed_watermark_bytes(
                src_img,
                watermark_id=watermark_id,
                secret_key=key,
                strength=strength,
                jpeg_quality=jpeg_quality,
            )
            psnrs.append(psnr)

            new_file_name = Path(file_name).stem + ".jpg"
            new_rec = dict(rec)
            new_rec["file_name"] = new_file_name
            new_rec["width"] = width
            new_rec["height"] = height
            new_rec["sha256"] = compute_sha256_bytes(wm_bytes)
            sealed_records.append(new_rec)
            sealed_files.append((f"images/{new_file_name}", wm_bytes))

        manifest_bytes = "".join(canonical_json_dumps(r) + "\n" for r in sealed_records).encode("utf-8")
        notice_bytes = _build_release_notice(
            release_id=release_id,
            recipient=recipient,
            issued_at_utc=issued_at_utc,
            image_count=len(sealed_records),
            shoot_ids=shoot_ids,
        ).encode("utf-8")

        meta_obj = {
            "schema_version": "0.1",
            "release_id": release_id,
            "recipient": recipient,
            "issued_at_utc": issued_at_utc,
            "image_count": len(sealed_records),
            "excluded_rejected_count": excluded_rejected,
            "shoot_ids": shoot_ids,
            "watermark_version": WATERMARK_VERSION,
            "watermarked": True,
        }
        meta_bytes = (canonical_json_dumps(meta_obj) + "\n").encode("utf-8")

        all_entries = sorted(
            [
                *sealed_files,
                ("labeled_manifest.jsonl", manifest_bytes),
                ("RELEASE_NOTICE.txt", notice_bytes),
                ("SEAL_METADATA.json", meta_bytes),
            ],
            key=lambda item: item[0],
        )
        checksum_lines = [f"{compute_sha256_bytes(data)}  {rel}" for rel, data in all_entries]
        sums_bytes = ("\n".join(checksum_lines) + "\n").encode("utf-8")

        tar_buf = BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for rel, data in [*all_entries, ("SHA256SUMS", sums_bytes)]:
                _add_tar_bytes(tar, rel, data)
        tar_bytes = tar_buf.getvalue()

        output_tar_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(output_tar_path, tar_bytes)

    tar_sha256 = compute_sha256_bytes(tar_bytes)
    min_psnr = round(min(psnrs), 2)
    mean_psnr = round(sum(psnrs) / len(psnrs), 2)

    ledger_entry = {
        "release_id": release_id,
        "recipient": recipient,
        "watermark_id": watermark_id,
        "issued_at_utc": issued_at_utc,
        "image_count": len(sealed_records),
        "excluded_rejected_count": excluded_rejected,
        "shoot_ids": shoot_ids,
        "tar_name": output_tar_path.name,
        "tar_sha256": tar_sha256,
        "min_psnr_db": min_psnr,
        "mean_psnr_db": mean_psnr,
    }
    _append_ledger_entry(ledger_path, ledger_entry)

    return {
        "ok": True,
        "release_id": release_id,
        "recipient": recipient,
        "watermark_id": watermark_id,
        "issued_at_utc": issued_at_utc,
        "output_tar": str(output_tar_path),
        "tar_sha256": tar_sha256,
        "ledger_path": str(ledger_path),
        "image_count": len(sealed_records),
        "excluded_rejected_count": excluded_rejected,
        "shoot_ids": shoot_ids,
        "min_psnr_db": min_psnr,
        "mean_psnr_db": mean_psnr,
    }


def verify_watermark_release(
    image_path: Path,
    *,
    secret_key: str,
    ledger_path: Path | None = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict[str, Any]:
    """Extract forensic watermark from a suspect image and optionally resolve recipient via local ledger."""
    key = validate_secret_key(secret_key)
    result = extract_watermark_file(image_path, secret_key=key, min_confidence=min_confidence)
    matched: list[dict[str, Any]] = []
    if ledger_path is not None:
        if not ledger_path.is_file():
            raise SchemaValidationError(f"找不到分发台账文件: {ledger_path}")
        try:
            lines = ledger_path.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError) as exc:
            raise SchemaValidationError(f"无法读取分发台账: {ledger_path}") from exc
        if result["detected"] and result["watermark_id"]:
            for idx, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except ValueError as exc:
                    raise SchemaValidationError(f"分发台账第 {idx} 行不是有效 JSON。") from exc
                if isinstance(entry, dict) and entry.get("watermark_id") == result["watermark_id"]:
                    matched.append(
                        {
                            "release_id": entry.get("release_id"),
                            "recipient": entry.get("recipient"),
                            "issued_at_utc": entry.get("issued_at_utc"),
                            "tar_name": entry.get("tar_name"),
                            "shoot_ids": entry.get("shoot_ids", []),
                        }
                    )
    return {
        "ok": True,
        **result,
        "matched_releases": matched,
    }
