"""Controlled Tier-2 release sealing with per-recipient forensic watermarks."""

from __future__ import annotations

import json
import os
import re
import tarfile
import tempfile
import threading
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from .contracts import (
    check_output_dir,
    compute_sha256_file,
    canonical_json_dumps,
    compute_sha256_bytes,
    ensure_within_root,
    read_jsonl,
    validate_portable_filename,
    write_jsonl_atomic,
)
from .errors import ImageIntegrityError, PathSafetyError, SchemaValidationError
from .linter import lint_manifest
from .watermark import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_STRENGTH,
    WATERMARK_VERSION,
    derive_watermark_id,
    embed_watermark_bytes,
    extract_watermark_file,
    extract_watermark_image,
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


_LEDGER_LOCK = threading.Lock()


def _append_ledger_entry(ledger_path: Path, entry: dict[str, Any]) -> None:
    """Serialize local writers and fail explicitly on a concurrent CLI process."""
    check_output_dir(ledger_path.parent)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock = ledger_path.with_name(f".{ledger_path.name}.lock")
    with _LEDGER_LOCK:
        try:
            lock.touch(exist_ok=False)
        except FileExistsError as exc:
            raise PathSafetyError("分发台账已锁定，请确认没有其他签发进程后重试。") from exc
        try:
            if ledger_path.is_symlink() or (ledger_path.exists() and not ledger_path.is_file()):
                raise PathSafetyError("分发台账必须为普通文件。")
            entries = read_jsonl(ledger_path) if ledger_path.exists() else []
            if any(not isinstance(row.get("watermark_id"), str) for row in entries):
                raise SchemaValidationError("指定文件含非签发记录，请检查分发台账路径。")
            write_jsonl_atomic(ledger_path, [*entries, entry])
        finally:
            lock.unlink(missing_ok=True)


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
    check_output_dir(output_tar_path.parent)
    if output_tar_path.exists() or output_tar_path.is_symlink():
        raise PathSafetyError("签发快照不可覆盖，请指定新的 .tar 文件路径。")
    protected = {manifest_path.resolve(), output_tar_path.resolve()}
    if policy_path is not None:
        protected.add(policy_path.resolve())
    if ledger_path.resolve() in protected or ledger_path.resolve().is_relative_to(images_dir.resolve()):
        raise PathSafetyError("分发台账必须与输入文件、图片目录及签发快照分开。")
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

    output_tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ofaf_seal_", dir=output_tar_path.parent.resolve()) as tmp_name:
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
        sealed_files: dict[str, Path] = {}
        psnrs: list[float] = []
        shoot_ids = sorted({str(rec["shoot_id"]) for rec in active_records})

        for rec in active_records:
            file_name = validate_portable_filename(rec["file_name"], allow_extensions=frozenset({".jpg", ".png"}))
            src_img = ensure_within_root(images_dir, images_dir / file_name)
            new_file_name = Path(file_name).stem + ".jpg"
            arcname = f"images/{new_file_name}"
            if arcname in sealed_files:
                raise SchemaValidationError("图片转为 JPEG 后文件名重复，请先修正清单。")
            source = src_img.read_bytes()
            if compute_sha256_bytes(source) != rec["sha256"]:
                raise ImageIntegrityError("签发期间图片发生变更，请重新体检。")
            snapshot = tmp_dir / "source"
            snapshot.write_bytes(source)
            wm_bytes, width, height, psnr = embed_watermark_bytes(
                snapshot,
                watermark_id=watermark_id,
                secret_key=key,
                strength=strength,
                jpeg_quality=jpeg_quality,
            )
            with Image.open(BytesIO(wm_bytes)) as encoded:
                verified = extract_watermark_image(encoded, secret_key=key)
            if verified["watermark_id"] != watermark_id:
                raise ImageIntegrityError(f"图片 {file_name} 编码后无法验证水印，请检查尺寸及 JPEG 质量。")
            psnrs.append(psnr)

            new_rec = dict(rec)
            new_rec["file_name"] = new_file_name
            new_rec["width"] = width
            new_rec["height"] = height
            new_rec["sha256"] = compute_sha256_bytes(wm_bytes)
            sealed_records.append(new_rec)
            sealed_files[arcname] = tmp_dir / new_file_name
            sealed_files[arcname].write_bytes(wm_bytes)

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

        metadata = {
            "labeled_manifest.jsonl": manifest_bytes,
            "RELEASE_NOTICE.txt": notice_bytes,
            "SEAL_METADATA.json": meta_bytes,
        }
        staged_tar = tmp_dir / "snapshot.tar"
        checksum_lines = []
        with tarfile.open(staged_tar, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for rel in sorted([*sealed_files, *metadata]):
                data = sealed_files[rel].read_bytes() if rel in sealed_files else metadata[rel]
                checksum_lines.append(f"{compute_sha256_bytes(data)}  {rel}")
                _add_tar_bytes(tar, rel, data)
            _add_tar_bytes(tar, "SHA256SUMS", ("\n".join(checksum_lines) + "\n").encode("utf-8"))
        tar_sha256 = compute_sha256_file(staged_tar)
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
        # Atomic create without replacing another concurrent release.
        if os.name == "nt":
            os.rename(staged_tar, output_tar_path)  # Windows rename refuses existing destinations.
        else:
            os.link(staged_tar, output_tar_path)
        try:
            _append_ledger_entry(ledger_path, ledger_entry)
        except BaseException:
            output_tar_path.unlink()
            raise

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
