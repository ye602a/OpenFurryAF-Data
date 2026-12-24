"""Tests for forensic blind watermarking and controlled Tier-2 release sealing."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from openfurryaf_data.contracts import compute_sha256_bytes, read_jsonl, write_jsonl_atomic
from openfurryaf_data.errors import ImageIntegrityError, PathSafetyError, PolicyViolationError, SchemaValidationError
from openfurryaf_data.linter import lint_manifest
from openfurryaf_data.release import _append_ledger_entry, seal_release, verify_watermark_release
from openfurryaf_data.watermark import (
    derive_watermark_id,
    embed_watermark_bytes,
    embed_watermark_image,
    extract_watermark_image,
)

TEST_KEY = "unit-test-maintainer-secret-key-2026"


def _make_textured_image(path: Path, width: int = 1024, height: int = 768, seed: int = 7) -> bytes:
    """Create a synthetic natural-like gradient+texture JPEG (zero real photos)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    base_r = (90 + 70 * np.sin(xx / 45.0) + 35 * np.cos(yy / 38.0))
    base_g = (110 + 55 * np.cos((xx + yy) / 60.0))
    base_b = (125 + 65 * np.sin((xx - yy) / 52.0))
    noise = rng.normal(0.0, 14.0, size=(height, width, 3))
    arr = np.clip(np.stack([base_r, base_g, base_b], axis=-1) + noise, 0, 255).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def _sample_record(
    image_id: str,
    file_name: str,
    sha256: str,
    *,
    width: int = 1024,
    height: int = 768,
    shoot_id: str = "shoot_rel001",
    consent_tier: str = "L1_dual_consent",
    review_status: str = "approved",
    privacy_status: str | None = None,
    privacy_scrubbed: bool = False,
) -> dict:
    return {
        "schema_version": "0.1",
        "image_id": image_id,
        "file_name": file_name,
        "sha256": sha256,
        "width": width,
        "height": height,
        "orientation": "landscape",
        "shoot_id": shoot_id,
        "consent_tier": consent_tier,
        "privacy_scrubbed": privacy_scrubbed,
        "privacy_status": privacy_status,
        "sample_type": "positive",
        "neg_category": None,
        "style_tags": ["kemono"],
        "scene_tags": ["studio_or_commission"],
        "review_status": review_status,
        "label_source": "manual",
        "annotations": [
            {"ann_id": 1, "category": "body", "bbox_xyxy": [0.15, 0.10, 0.85, 0.92], "instance_id": 1, "parent_ann_id": None},
            {"ann_id": 2, "category": "head", "bbox_xyxy": [0.30, 0.14, 0.70, 0.56], "instance_id": 1, "parent_ann_id": 1},
            {"ann_id": 3, "category": "eye", "bbox_xyxy": [0.38, 0.28, 0.45, 0.36], "instance_id": 1, "parent_ann_id": 2},
        ],
    }


class WatermarkRobustnessTests(unittest.TestCase):
    def test_embed_extract_and_survive_jpeg_and_downscale(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "synthetic.jpg"
            _make_textured_image(img_path, 1024, 768, seed=11)
            wm_id = derive_watermark_id(TEST_KEY, release_id="v0.1.0", recipient="fanhuahrg", nonce="n1")

            with Image.open(img_path) as orig:
                unmarked = extract_watermark_image(orig, secret_key=TEST_KEY)
            self.assertFalse(unmarked["detected"])

            wm_bytes, w, h, psnr = embed_watermark_bytes(img_path, watermark_id=wm_id, secret_key=TEST_KEY)
            self.assertEqual((w, h), (1024, 768))
            self.assertGreater(psnr, 35.0)

            wm_img = Image.open(BytesIO(wm_bytes))
            wm_img.load()
            self.assertEqual(len(wm_img.getexif()), 0)

            # Exact recovery
            res_exact = extract_watermark_image(wm_img, secret_key=TEST_KEY)
            self.assertTrue(res_exact["detected"])
            self.assertEqual(res_exact["watermark_id"], wm_id)
            self.assertTrue(res_exact["crc_ok"])

            # Wrong secret key must fail
            res_wrong = extract_watermark_image(wm_img, secret_key="wrong-secret-key-9999")
            self.assertFalse(res_wrong["detected"])
            self.assertIsNone(res_wrong["watermark_id"])

            # Recompression at JPEG Q=75
            buf75 = BytesIO()
            wm_img.save(buf75, format="JPEG", quality=75)
            res_q75 = extract_watermark_image(Image.open(BytesIO(buf75.getvalue())), secret_key=TEST_KEY)
            self.assertTrue(res_q75["detected"])
            self.assertEqual(res_q75["watermark_id"], wm_id)

            # Downscale to 512 long edge + JPEG Q=75
            small = wm_img.copy()
            small.thumbnail((512, 512), Image.Resampling.LANCZOS)
            buf_small = BytesIO()
            small.save(buf_small, format="JPEG", quality=75)
            res_small = extract_watermark_image(Image.open(BytesIO(buf_small.getvalue())), secret_key=TEST_KEY)
            self.assertTrue(res_small["detected"])
            self.assertEqual(res_small["watermark_id"], wm_id)

    def test_odd_grayscale_and_alpha_flattening(self):
        kwargs = dict(watermark_id="abcdef01234", secret_key=TEST_KEY)
        gray = Image.new("L", (769, 577), 128)
        rgba = Image.new("RGBA", gray.size, (240, 40, 5, 0))
        marked, _ = embed_watermark_image(gray, **kwargs)
        transparent, _ = embed_watermark_image(rgba, **kwargs)
        self.assertEqual(marked.size, gray.size)
        self.assertEqual(marked.tobytes(), transparent.tobytes())
        self.assertEqual(extract_watermark_image(marked, secret_key=TEST_KEY)["watermark_id"], kwargs["watermark_id"])
        with self.assertRaises(ImageIntegrityError):
            embed_watermark_image(Image.new("RGB", (0, 10)), **kwargs)

    def test_invalid_secret_key_and_strength_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "synthetic.jpg"
            _make_textured_image(img_path, 256, 256, seed=3)
            with self.assertRaises(PolicyViolationError):
                derive_watermark_id("short", release_id="v1", recipient="bob", nonce="x")
            with self.assertRaises(SchemaValidationError):
                embed_watermark_bytes(img_path, watermark_id="0123456789a", secret_key=TEST_KEY, strength=2.0)


class ReleaseSealingTests(unittest.TestCase):
    def _build_fixture(self, root: Path, *, review_status_2: str = "approved", l2_status: str = "no_bystander"):
        imgs = root / "images"
        imgs.mkdir()
        raw1 = _make_textured_image(imgs / "shoot_rel001_0001.jpg", 1024, 768, seed=21)
        raw2 = _make_textured_image(imgs / "shoot_rel001_0002.jpg", 1024, 768, seed=22)
        raw3 = _make_textured_image(imgs / "shoot_rel001_0003.jpg", 1024, 768, seed=23)
        records = [
            _sample_record("shoot_rel001_0001", "shoot_rel001_0001.jpg", compute_sha256_bytes(raw1)),
            _sample_record(
                "shoot_rel001_0002",
                "shoot_rel001_0002.jpg",
                compute_sha256_bytes(raw2),
                consent_tier="L2_public_scrubbed",
                review_status=review_status_2,
                privacy_status=l2_status,
                privacy_scrubbed=(l2_status == "scrubbed"),
            ),
            _sample_record(
                "shoot_rel001_0003",
                "shoot_rel001_0003.jpg",
                compute_sha256_bytes(raw3),
                review_status="rejected",
            ),
        ]
        manifest = root / "manifest.jsonl"
        write_jsonl_atomic(manifest, records)
        return manifest, imgs

    def test_seal_release_and_verify_ledger_attribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, imgs = self._build_fixture(root)
            out_tar = root / "ofaf_v0.1.0_fanhuahrg.tar"
            ledger = root / "private_release_ledger.jsonl"

            res = seal_release(
                manifest,
                images_dir=imgs,
                output_tar_path=out_tar,
                release_id="v0.1.0-pilot50",
                recipient="fanhuahrg",
                ledger_path=ledger,
                secret_key=TEST_KEY,
                nonce="fixed-nonce",
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["image_count"], 2)
            self.assertEqual(res["excluded_rejected_count"], 1)
            self.assertTrue(out_tar.is_file())
            self.assertTrue(ledger.is_file())

            # Extract sealed tar and verify lint passes cleanly + forensic watermark matches ledger
            unpacked = root / "unpacked"
            unpacked.mkdir()
            with tarfile.open(out_tar, "r") as tf:
                names = tf.getnames()
                self.assertIn("RELEASE_NOTICE.txt", names)
                self.assertIn("SEAL_METADATA.json", names)
                self.assertIn("SHA256SUMS", names)
                self.assertIn("labeled_manifest.jsonl", names)
                self.assertNotIn("images/shoot_rel001_0003.jpg", names)
                tf.extractall(unpacked, filter="data")

            lint_res = lint_manifest(
                unpacked / "labeled_manifest.jsonl",
                images_dir=unpacked / "images",
                strict_l2_scrubbed=True,
                require_reviewed=True,
            )
            self.assertTrue(lint_res["ok"], lint_res["errors"])

            # Verify watermark on extracted image resolves back to fanhuahrg
            check = verify_watermark_release(
                unpacked / "images" / "shoot_rel001_0002.jpg",
                secret_key=TEST_KEY,
                ledger_path=ledger,
            )
            self.assertTrue(check["detected"])
            self.assertEqual(check["watermark_id"], res["watermark_id"])
            self.assertEqual(len(check["matched_releases"]), 1)
            self.assertEqual(check["matched_releases"][0]["recipient"], "fanhuahrg")
            self.assertEqual(check["matched_releases"][0]["release_id"], "v0.1.0-pilot50")

    def test_atomic_ledger_and_publishing_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = root / "ledger.jsonl"
            rows = [{"watermark_id": f"{i:011x}"} for i in range(12)]
            with ThreadPoolExecutor(6) as pool:
                list(pool.map(lambda row: _append_ledger_entry(ledger, row), rows))
            self.assertCountEqual(read_jsonl(ledger), rows)
            ledger.write_bytes(b"bad ledger")
            manifest, imgs = self._build_fixture(root)
            out = root / "output.tar"
            args = dict(images_dir=imgs, output_tar_path=out, release_id="v1", recipient="unit", secret_key=TEST_KEY)
            for alias in (out, manifest, imgs / "ledger.jsonl"):
                with self.assertRaises(PathSafetyError):
                    seal_release(manifest, ledger_path=alias, **args)
            with self.assertRaises(SchemaValidationError):
                seal_release(manifest, ledger_path=ledger, **args)
            self.assertFalse(out.exists())
            self.assertEqual(ledger.read_bytes(), b"bad ledger")
            out.write_bytes(b"existing")
            with self.assertRaises(PathSafetyError):
                seal_release(manifest, ledger_path=ledger, **args)
            self.assertEqual(out.read_bytes(), b"existing")

    def test_filename_collision_tiny_image_and_changed_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, imgs = self._build_fixture(root)
            ledger, out = root / "ledger.jsonl", root / "output.tar"
            args = dict(images_dir=imgs, output_tar_path=out, release_id="v1", recipient="unit",
                        secret_key=TEST_KEY, ledger_path=ledger)
            rows = read_jsonl(manifest)
            first = imgs / rows[0]["file_name"]
            other = first.with_suffix(".png")
            with Image.open(imgs / rows[1]["file_name"]) as img:
                img.save(other)
            rows[1].update(file_name=other.name, sha256=compute_sha256_bytes(other.read_bytes()))
            write_jsonl_atomic(manifest, rows)
            with self.assertRaisesRegex(SchemaValidationError, "文件名重复"):
                seal_release(manifest, **args)
            with patch("openfurryaf_data.release.compute_sha256_bytes", return_value="0" * 64):
                with self.assertRaisesRegex(ImageIntegrityError, "变更"):
                    seal_release(manifest, **args)
            Image.new("RGB", (80, 64), "gray").save(first)
            rows[0].update(width=80, height=64, sha256=compute_sha256_bytes(first.read_bytes()))
            write_jsonl_atomic(manifest, rows[:1])
            with self.assertRaisesRegex(ImageIntegrityError, "无法验证水印"):
                seal_release(manifest, **args)
            self.assertFalse(out.exists())
            self.assertFalse(ledger.exists())

    def test_tar_reproducible_at_fixed_issuance_time(self):
        with tempfile.TemporaryDirectory() as tmp, patch("openfurryaf_data.release.datetime") as clock:
            clock.now.return_value.strftime.return_value = "2026-01-01T00:00:00Z"
            root = Path(tmp)
            manifest, imgs = self._build_fixture(root)
            hashes = []
            for i in range(2):
                result = seal_release(manifest, images_dir=imgs, output_tar_path=root / f"{i}.tar",
                                      release_id="v1", recipient="unit", secret_key=TEST_KEY,
                                      ledger_path=root / "ledger.jsonl", nonce="fixed")
                hashes.append(result["tar_sha256"])
            self.assertEqual(hashes[0], hashes[1])

    def test_seal_release_blocks_draft_auto_and_unchecked_l2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root1 = Path(tmp) / "case_draft"
            root1.mkdir()
            m1, i1 = self._build_fixture(root1, review_status_2="draft_auto")
            with self.assertRaises(SchemaValidationError) as ctx1:
                seal_release(
                    m1,
                    images_dir=i1,
                    output_tar_path=root1 / "out.tar",
                    release_id="v0.1.0",
                    recipient="dev_a",
                    ledger_path=root1 / "ledger.jsonl",
                    secret_key=TEST_KEY,
                )
            self.assertFalse((root1 / "out.tar").exists())
            self.assertEqual(ctx1.exception.exit_code, 13)

            root2 = Path(tmp) / "case_l2"
            root2.mkdir()
            m2, i2 = self._build_fixture(root2, l2_status="unchecked")
            with self.assertRaises(SchemaValidationError) as ctx2:
                seal_release(
                    m2,
                    images_dir=i2,
                    output_tar_path=root2 / "out.tar",
                    release_id="v0.1.0",
                    recipient="dev_a",
                    ledger_path=root2 / "ledger.jsonl",
                    secret_key=TEST_KEY,
                )
            self.assertFalse((root2 / "out.tar").exists())
            self.assertEqual(ctx2.exception.exit_code, 13)

    def test_cli_seal_release_and_verify_watermark_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, imgs = self._build_fixture(root)
            out_tar = root / "cli_sealed.tar"
            ledger = root / "cli_release_ledger.jsonl"

            env = os.environ.copy()
            env["PYTHONPATH"] = str(SRC)
            env["OFAF_WATERMARK_KEY"] = TEST_KEY

            seal_proc = subprocess.run(
                [
                    sys.executable,
                    "-O",
                    "-m",
                    "openfurryaf_data",
                    "seal-release",
                    "--manifest",
                    str(manifest),
                    "--images-dir",
                    str(imgs),
                    "--out",
                    str(out_tar),
                    "--release-id",
                    "v0.1.1-test",
                    "--recipient",
                    "dev_beta",
                    "--ledger",
                    str(ledger),
                    "--json",
                ],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(seal_proc.returncode, 0, seal_proc.stderr)
            seal_json = json.loads(seal_proc.stdout)
            self.assertTrue(seal_json["ok"])
            self.assertEqual(seal_json["recipient"], "dev_beta")

            unpacked = root / "unpacked"
            unpacked.mkdir()
            with tarfile.open(out_tar, "r") as tf:
                tf.extractall(unpacked, filter="data")

            verify_proc = subprocess.run(
                [
                    sys.executable,
                    "-O",
                    "-m",
                    "openfurryaf_data",
                    "verify-watermark",
                    "--image",
                    str(unpacked / "images" / "shoot_rel001_0001.jpg"),
                    "--ledger",
                    str(ledger),
                    "--json",
                ],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(verify_proc.returncode, 0, verify_proc.stderr)
            verify_json = json.loads(verify_proc.stdout)
            self.assertTrue(verify_json["detected"])
            self.assertEqual(verify_json["matched_releases"][0]["recipient"], "dev_beta")

            # Missing secret key fails with exit code 15
            env_no_key = os.environ.copy()
            env_no_key["PYTHONPATH"] = str(SRC)
            env_no_key.pop("OFAF_WATERMARK_KEY", None)
            fail_proc = subprocess.run(
                [
                    sys.executable,
                    "-O",
                    "-m",
                    "openfurryaf_data",
                    "verify-watermark",
                    "--image",
                    str(unpacked / "images" / "shoot_rel001_0001.jpg"),
                    "--json",
                ],
                env=env_no_key,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(fail_proc.returncode, 15)

    def test_synthetic_demo_builder_passes_lint(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "synthetic_demo"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(SRC)
            proc = subprocess.run(
                [sys.executable, "-O", str(ROOT / "examples" / "build_synthetic_demo.py"), "--out", str(out_dir)],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("已生成 6 张", proc.stdout)
            marker = out_dir / "raw_manifest.jsonl"
            original = marker.read_bytes()
            retry = subprocess.run(proc.args, env=env, capture_output=True, encoding="utf-8")
            self.assertNotEqual(retry.returncode, 0)
            self.assertIn("空的输出目录", retry.stderr)
            self.assertEqual(marker.read_bytes(), original)
            lint_res = lint_manifest(
                out_dir / "raw_manifest.jsonl",
                images_dir=out_dir / "images",
            )
            self.assertTrue(lint_res["ok"], lint_res["errors"])
            self.assertEqual(lint_res["total_records"], 6)
            self.assertTrue((out_dir / "demo_model_overlay.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
