"""Pure NumPy/Pillow canonical-grid 8x8 DCT blind forensic watermark.

Design goals:
- Zero external dependencies beyond Pillow and NumPy.
- Canonical 512x512 luminance macro-block grid (64x64 = 4096 blocks) with
  keyed pseudo-random permutation and 64x bit repetition so the embedded
  64-bit payload (4-bit version + 44-bit watermark_id + 16-bit CRC-16)
  survives both JPEG recompression and arbitrary aspect-preserving downscaling.
- Residual-only delta upsampling keeps visual fidelity high (typically PSNR > 40 dB)
  and does not alter object bounding boxes or detector features.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .errors import ImageIntegrityError, PolicyViolationError, SchemaValidationError

WATERMARK_VERSION = 0x1
PAYLOAD_BITS = 64
GRID_SIZE = 512
BLOCK_SIZE = 8
BLOCKS_PER_AXIS = GRID_SIZE // BLOCK_SIZE  # 64
TOTAL_BLOCKS = BLOCKS_PER_AXIS * BLOCKS_PER_AXIS  # 4096
REPEATS_PER_BIT = TOTAL_BLOCKS // PAYLOAD_BITS  # 64

DEFAULT_STRENGTH = 16.0
MIN_STRENGTH = 8.0
MAX_STRENGTH = 45.0
DEFAULT_MIN_CONFIDENCE = 0.18

RE_WATERMARK_ID = re.compile(r"^[a-f0-9]{11}$")

# Two symmetric mid-frequency coefficient pairs per 8x8 DCT block.
# Differential encoding cancels global brightness shifts and DC quantization.
_PAIR_A = ((2, 3), (3, 2))
_PAIR_B = ((2, 4), (4, 2))


def _build_dct_matrix(n: int = BLOCK_SIZE) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    mat = np.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0, :] *= math.sqrt(1.0 / n)
    mat[1:, :] *= math.sqrt(2.0 / n)
    return mat


_DCT_M = _build_dct_matrix(BLOCK_SIZE)
_DCT_MT = _DCT_M.T


def _crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def validate_secret_key(secret_key: str | None) -> str:
    if not isinstance(secret_key, str) or len(secret_key.strip()) < 8:
        raise PolicyViolationError(
            "缺少有效的维护者水印密钥（至少 8 个字符）。",
            hint="请通过环境变量 OFAF_WATERMARK_KEY 或 --secret-key 提供维护者私密密钥，严禁将密钥写入公开仓库。",
        )
    return secret_key.strip()


def validate_watermark_id(watermark_id: str) -> str:
    if not isinstance(watermark_id, str) or not RE_WATERMARK_ID.fullmatch(watermark_id):
        raise SchemaValidationError(
            "watermark_id 必须为 11 位小写十六进制字符串（44 位指纹）。",
        )
    return watermark_id


def derive_watermark_id(secret_key: str, *, release_id: str, recipient: str, nonce: str) -> str:
    key = validate_secret_key(secret_key)
    digest = hmac.new(
        key.encode("utf-8"),
        f"OFAF-WM-ID-V1|{release_id}|{recipient}|{nonce}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return digest[:11]


def _encode_payload_bits(watermark_id: str) -> np.ndarray:
    wm_hex = validate_watermark_id(watermark_id)
    header_hex = f"{WATERMARK_VERSION:x}{wm_hex}"  # 12 hex chars = 48 bits = 6 bytes
    header_bytes = bytes.fromhex(header_hex)
    crc = _crc16_ccitt(header_bytes)
    full_bytes = header_bytes + crc.to_bytes(2, "big")
    bits = np.unpackbits(np.frombuffer(full_bytes, dtype=np.uint8))
    return bits


def _decode_payload_bits(bits: np.ndarray) -> tuple[bool, bool, str | None]:
    packed = np.packbits(bits.astype(np.uint8)).tobytes()
    header_bytes = packed[:6]
    stored_crc = int.from_bytes(packed[6:8], "big")
    calc_crc = _crc16_ccitt(header_bytes)
    crc_ok = stored_crc == calc_crc
    version = (header_bytes[0] >> 4) & 0xF
    version_ok = version == WATERMARK_VERSION
    wm_hex = header_bytes.hex()[1:]
    if crc_ok and version_ok and RE_WATERMARK_ID.fullmatch(wm_hex):
        return True, True, wm_hex
    return crc_ok, version_ok, None


def _keyed_block_indices(secret_key: str) -> np.ndarray:
    """Deterministic keyed permutation of all 4096 canonical blocks."""
    key = validate_secret_key(secret_key)
    seed_bytes = hmac.new(
        key.encode("utf-8"),
        b"OFAF-WM-PERM-V1",
        hashlib.sha256,
    ).digest()
    seed_int = int.from_bytes(seed_bytes[:8], "big")
    rng = np.random.default_rng(seed_int)
    return rng.permutation(TOTAL_BLOCKS)


def _blocks_to_dct(grid: np.ndarray) -> np.ndarray:
    # grid shape: (512, 512) -> (64, 64, 8, 8) -> (4096, 8, 8)
    blocks = grid.reshape(BLOCKS_PER_AXIS, BLOCK_SIZE, BLOCKS_PER_AXIS, BLOCK_SIZE)
    blocks = blocks.transpose(0, 2, 1, 3).reshape(TOTAL_BLOCKS, BLOCK_SIZE, BLOCK_SIZE)
    return _DCT_M @ blocks @ _DCT_MT


def _dct_to_grid(coeffs: np.ndarray) -> np.ndarray:
    blocks = _DCT_MT @ coeffs @ _DCT_M
    blocks = blocks.reshape(BLOCKS_PER_AXIS, BLOCKS_PER_AXIS, BLOCK_SIZE, BLOCK_SIZE)
    return blocks.transpose(0, 2, 1, 3).reshape(GRID_SIZE, GRID_SIZE)


def _compute_psnr(orig_rgb: np.ndarray, mod_rgb: np.ndarray) -> float:
    diff = orig_rgb.astype(np.float64) - mod_rgb.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return round(10.0 * math.log10((255.0 * 255.0) / mse), 2)


def embed_watermark_image(
    image: Image.Image,
    *,
    watermark_id: str,
    secret_key: str,
    strength: float = DEFAULT_STRENGTH,
) -> tuple[Image.Image, float]:
    """Return a watermarked RGB PIL image and its RGB PSNR in dB."""
    if not isinstance(strength, (int, float)) or isinstance(strength, bool) or not math.isfinite(strength):
        raise SchemaValidationError("水印强度必须为有限数字。")
    if not (MIN_STRENGTH <= float(strength) <= MAX_STRENGTH):
        raise SchemaValidationError(f"水印强度必须在 {MIN_STRENGTH} 至 {MAX_STRENGTH} 之间。")
    bits = _encode_payload_bits(watermark_id)
    perm = _keyed_block_indices(secret_key)

    if min(image.size) <= 0:
        raise ImageIntegrityError("水印图片尺寸无效。")
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, (128, 128, 128))
        rgb.paste(rgba, mask=rgba.getchannel("A"))
    else:
        rgb = image.convert("RGB")
    orig_rgb_np = np.asarray(rgb, dtype=np.uint8)
    ycbcr = rgb.convert("YCbCr")
    y_ch, cb_ch, cr_ch = ycbcr.split()
    orig_w, orig_h = rgb.size

    y_canon = np.asarray(
        y_ch.resize((GRID_SIZE, GRID_SIZE), Image.Resampling.BILINEAR),
        dtype=np.float64,
    )
    coeffs = _blocks_to_dct(y_canon)
    margin = float(strength)

    for bit_idx in range(PAYLOAD_BITS):
        sign = 1.0 if bits[bit_idx] == 1 else -1.0
        block_ids = perm[bit_idx * REPEATS_PER_BIT : (bit_idx + 1) * REPEATS_PER_BIT]
        for (u1, v1), (u2, v2) in (_PAIR_A, _PAIR_B):
            c1 = coeffs[block_ids, u1, v1]
            c2 = coeffs[block_ids, u2, v2]
            diff = c1 - c2
            signed_diff = sign * diff
            need = np.maximum(0.0, margin - signed_diff)
            delta = 0.5 * sign * need
            coeffs[block_ids, u1, v1] = c1 + delta
            coeffs[block_ids, u2, v2] = c2 - delta

    y_mod_canon = _dct_to_grid(coeffs)
    delta_canon = y_mod_canon - y_canon

    # Upsample/resample ONLY the luminance residual so sharp edges stay crisp.
    delta_img = Image.fromarray(delta_canon.astype(np.float32), mode="F")
    delta_full = np.asarray(
        delta_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    y_full = np.asarray(y_ch, dtype=np.float32)
    y_out = np.clip(np.rint(y_full + delta_full), 0.0, 255.0).astype(np.uint8)

    out_rgb = Image.merge("YCbCr", (Image.fromarray(y_out, mode="L"), cb_ch, cr_ch)).convert("RGB")
    out_rgb_np = np.asarray(out_rgb, dtype=np.uint8)
    psnr = _compute_psnr(orig_rgb_np, out_rgb_np)
    return out_rgb, psnr


def embed_watermark_bytes(
    image_path: Path,
    *,
    watermark_id: str,
    secret_key: str,
    strength: float = DEFAULT_STRENGTH,
    jpeg_quality: int = 92,
) -> tuple[bytes, int, int, float]:
    """Load an image, embed an invisible forensic watermark, and encode clean EXIF-free JPEG bytes."""
    if type(jpeg_quality) is not int or not (1 <= jpeg_quality <= 100):
        raise SchemaValidationError("jpeg_quality 必须是 1 至 100 的整数。")
    try:
        with Image.open(image_path) as img:
            img.load()
            watermarked, psnr = embed_watermark_image(
                img,
                watermark_id=watermark_id,
                secret_key=secret_key,
                strength=strength,
            )
    except (OSError, ValueError) as exc:
        raise ImageIntegrityError(f"无法读取或嵌入水印到图片 {image_path.name}。") from exc

    watermarked.info.clear()
    buf = BytesIO()
    watermarked.save(buf, format="JPEG", quality=jpeg_quality)
    return buf.getvalue(), watermarked.width, watermarked.height, psnr


def extract_watermark_image(
    image: Image.Image,
    *,
    secret_key: str,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict[str, Any]:
    """Extract and verify the 64-bit blind forensic watermark from a PIL image."""
    if (
        not isinstance(min_confidence, (int, float))
        or isinstance(min_confidence, bool)
        or not math.isfinite(min_confidence)
        or not (0.0 <= float(min_confidence) <= 1.0)
    ):
        raise SchemaValidationError("min_confidence 必须在 0 至 1 之间。")
    perm = _keyed_block_indices(secret_key)

    y_ch = image.convert("RGB").convert("YCbCr").split()[0]
    y_canon = np.asarray(
        y_ch.resize((GRID_SIZE, GRID_SIZE), Image.Resampling.BILINEAR),
        dtype=np.float64,
    )
    coeffs = _blocks_to_dct(y_canon)

    bits = np.zeros(PAYLOAD_BITS, dtype=np.uint8)
    bit_scores = np.zeros(PAYLOAD_BITS, dtype=np.float64)

    for bit_idx in range(PAYLOAD_BITS):
        block_ids = perm[bit_idx * REPEATS_PER_BIT : (bit_idx + 1) * REPEATS_PER_BIT]
        diff_a = coeffs[block_ids, _PAIR_A[0][0], _PAIR_A[0][1]] - coeffs[block_ids, _PAIR_A[1][0], _PAIR_A[1][1]]
        diff_b = coeffs[block_ids, _PAIR_B[0][0], _PAIR_B[0][1]] - coeffs[block_ids, _PAIR_B[1][0], _PAIR_B[1][1]]
        # Soft-clip per-block score with tanh so high-contrast natural edges cannot dominate.
        votes = 0.5 * (np.tanh(diff_a / 12.0) + np.tanh(diff_b / 12.0))
        mean_vote = float(np.mean(votes))
        bits[bit_idx] = 1 if mean_vote >= 0.0 else 0
        bit_scores[bit_idx] = abs(mean_vote)

    crc_ok, version_ok, watermark_id = _decode_payload_bits(bits)
    mean_conf = round(float(np.mean(bit_scores)), 4)
    min_bit_conf = round(float(np.min(bit_scores)), 4)
    detected = bool(crc_ok and version_ok and watermark_id is not None and mean_conf >= float(min_confidence))

    return {
        "detected": detected,
        "watermark_id": watermark_id if detected else None,
        "crc_ok": crc_ok,
        "version_ok": version_ok,
        "confidence": mean_conf,
        "min_bit_confidence": min_bit_conf,
        "threshold": float(min_confidence),
    }


def extract_watermark_file(
    image_path: Path,
    *,
    secret_key: str,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict[str, Any]:
    if not image_path.is_file():
        raise SchemaValidationError(f"找不到待检测图片: {image_path}")
    try:
        with Image.open(image_path) as img:
            img.load()
            result = extract_watermark_image(img, secret_key=secret_key, min_confidence=min_confidence)
            result["image_path"] = str(image_path)
            result["image_size"] = [img.width, img.height]
            return result
    except (OSError, ValueError) as exc:
        raise ImageIntegrityError(f"无法读取待检测图片 {image_path.name}。") from exc
