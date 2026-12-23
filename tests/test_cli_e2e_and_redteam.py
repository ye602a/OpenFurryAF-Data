"""Synthetic, offline CLI integration and failure-parity tests."""

import ast
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from openfurryaf_data.auditor import audit_manifest
from openfurryaf_data.cli import main
from openfurryaf_data.contracts import (
    ALLOWED_NEG_CATEGORIES, atomic_stage_commit_dir, read_jsonl, validate_portable_filename,
    write_jsonl_atomic,
)
from openfurryaf_data.errors import ImageIntegrityError, PathSafetyError, SchemaValidationError
from openfurryaf_data.exporter import export_dataset
from openfurryaf_data.importers import import_xanylabeling
from openfurryaf_data.ingest import ingest_shoot, withdraw_shoot
from openfurryaf_data.linter import lint_manifest
from openfurryaf_data.split_dedup import run_split_dedup

ROOT = Path(__file__).resolve().parents[1]
L1, L2 = "L1_dual_consent", "L2_public_scrubbed"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8", newline="\n")


def sample():
    return {
        "schema_version": "0.1", "image_id": "img_0001", "file_name": "img_0001.jpg",
        "sha256": "a" * 64, "width": 160, "height": 96, "orientation": "landscape",
        "shoot_id": "shoot_000001", "consent_tier": L1, "sample_type": "positive",
        "scene_tags": ["outdoor_natural"], "annotations": [
            {"ann_id": 1, "category": "head", "instance_id": 1, "bbox_xyxy": [.1, .1, .7, .7]},
        ],
    }


class Fixtures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT, prefix="ofaf-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "合成 测试"
        self.root.mkdir()
        self.source = self.root / "manifest.jsonl"
        self.out = self.root / "output"
        self.images = self.root / "images"
        self.images.mkdir()

    def cli(self, optimized, *args, code=0, prefix=False):
        command = [sys.executable] + (["-O"] if optimized else []) + ["-m", "openfurryaf_data"]
        options = list(map(str, args))
        options.insert(0 if prefix else len(options), "--json")
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="ascii",
                   PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONOPTIMIZE", None)
        proc = subprocess.run(command + options, capture_output=True, cwd=self.root, env=env, timeout=60)
        stdout = proc.stdout.decode("utf-8")
        self.assertEqual(proc.returncode, code, (options, stdout, proc.stderr))
        self.assertEqual(stdout.count("\n"), 1, stdout)
        self.assertNotIn("\r", stdout)
        result = json.loads(stdout, parse_constant=self.fail)
        self.assertIsInstance(result, dict)
        if code:
            self.assertIs(result["ok"], False)
            self.assertEqual(result["exit_code"], code)
            self.assertRegex(result["hint"], "[一-龥]")
        elif "--no-fail-on-violation" not in args:
            self.assertIs(result["ok"], True, result)
        return result


class WorkflowTests(Fixtures):
    def _shoots(self, optimized, work):
        records = []
        categories = sorted(ALLOWED_NEG_CATEGORIES)
        for i in range(8 + len(categories)):
            shoot = f"shoot_{i:06d}"
            raw, batch = work / "原片" / shoot, work / shoot
            raw.mkdir(parents=True)
            positive = i < 8
            for j in range(5 if positive else 2):
                size = (96, 160) if j % 2 else (160, 96)
                image = Image.new("RGB", size, (12 * i, 40 * j, 120))
                draw = ImageDraw.Draw(image)
                draw.ellipse((8, 10, 64, 70), fill=(230, 60 + 9 * i, 20 + 32 * j))
                draw.rectangle((24, 24, 34, 30), fill="black")
                exif = Image.Exif()
                if i == j == 0:
                    exif[274], exif[315] = 6, "synthetic"
                image.save(raw / f"图{j}.jpg", exif=exif)
            if i == 9:
                shutil.copyfile(raw.parent / "shoot_000008" / "图0.jpg", raw / "副本.jpg")
            extra = (["--style", "kemono" if i % 2 else "mixed"] if positive else
                     ["--sample-type", "hard_negative", "--neg-category", categories[i - 8]])
            result = self.cli(optimized, "ingest", "--input", raw, "--out", batch,
                              "--shoot-id", shoot, "--consent", L2 if i == 0 else L1,
                              "--scene", "convention_indoor,action_motion", "--scene", "multi_character_group",
                              "--strict-corrupt", *extra, prefix=i % 2 == 0)
            manifest = Path(result["manifest_path"])
            self.assertEqual(result["manifest_sha256"], digest(manifest))
            self.assertEqual(result["rejected"], [])
            rows = read_jsonl(manifest)
            if i == 0:
                self.assertEqual((rows[0]["width"], rows[0]["height"]), (96, 160))
                self.assertFalse(rows[0]["privacy_scrubbed"])
                self.cli(optimized, "lint", "--manifest", manifest, "--allow-unlabeled-positives")
                # Explicitly model a human review of these synthetic images with no bystanders.
                for row in rows:
                    row["privacy_scrubbed"] = True
            for row in rows:
                name = row["file_name"]
                shutil.copyfile(batch / "images" / name, work / "images" / name)
            records.extend(rows)
        return records

    def _label(self, optimized, work, records):
        labels = work / "labels"
        labels.mkdir()
        coco = {"images": [], "annotations": [], "categories": [
            {"name": name, "id": i} for i, name in enumerate(("body", "head", "eye"))
        ]}
        for i, rec in enumerate(records[:40]):
            w, h = rec["width"], rec["height"]
            boxes = [(0, 1, [4, 4, w - 4, h - 4]), (1, 1, [8, 10, 64, 70]),
                     (2, 1, [24, 24, 34, 30])]
            if i == 0:
                boxes += [(1, 2, [68, 12, w, 64]), (2, 2, [72, 26, 80, 32])]
            if i < 20:
                shapes = [
                    {"label": coco["categories"][cat]["name"], "shape_type": "rectangle",
                     "group_id": group, "points": [box[:2], box[2:]],
                     "flags": {"truncated": group == 2 and cat == 1}}
                    for cat, group, box in boxes
                ]
                write_json(labels / (rec["image_id"] + ".json"),
                           {"imagePath": rec["file_name"], "imageWidth": w, "imageHeight": h, "shapes": shapes})
            else:
                coco["images"].append({"id": i, "file_name": rec["file_name"], "width": w, "height": h})
                for cat, group, (x, y, x2, y2) in boxes:
                    coco["annotations"].append({
                        "id": len(coco["annotations"]), "category_id": cat, "image_id": i,
                        "instance_id": group, "bbox": [x, y, x2 - x, y2 - y],
                    })
        write_json(work / "labels.json", coco)
        merged = []
        for fmt, source, subset in (("xanylabeling", labels, records[:20]),
                                    ("coco", work / "labels.json", records[20:])):
            raw, annotated = work / f"{fmt}_raw.jsonl", work / f"{fmt}.jsonl"
            write_jsonl_atomic(raw, subset)
            self.cli(optimized, "import", "--manifest", raw, "--source", source, "--format", fmt,
                     "--review-status", "approved", "--out", annotated)
            merged.extend(read_jsonl(annotated))
        head, eye = merged[0]["annotations"][-2:]
        self.assertTrue(head["truncated"])
        self.assertEqual(eye["parent_ann_id"], head["ann_id"])
        self.assertEqual(eye["instance_id"], 2)
        manifest = work / "labeled.jsonl"
        write_jsonl_atomic(manifest, merged)
        qc = self.cli(optimized, "lint", "--manifest", manifest, "--render-qc", work / "qc", "--strict-l2-scrubbed")
        self.assertEqual((qc["error_count"], qc["warning_count"]), (0, 0))
        self.assertEqual(len(qc["qc_rendered"]), 16)
        for path in qc["qc_rendered"]:
            with Image.open(path) as im:
                self.assertEqual(im.format, "PNG")
                im.verify()
        return manifest

    def _split(self, optimized, work, manifest):
        keys = [f"{r['image_id']}#inst:1" for r in read_jsonl(manifest)[:40]]
        keys.append("shoot_000000_0001#inst:2")
        vectors = np.eye(len(keys))
        for index in range(0, 40, 5):
            vectors[index + 1] = vectors[index]
        vectors[7] = vectors[12]  # An identity shared by two shoots.
        np.savez(work / "vectors.npz", item_keys=keys, embeddings=vectors)
        split = work / "split.jsonl"
        lock = work / "lock.txt"
        lock.write_bytes("shoot_000000\r\n".encode("utf-8-sig"))
        opts = ["--lock-eval-file", lock] if optimized else ["--lock-eval", "shoot_000000"]
        result = self.cli(optimized, "split-dedup", "--manifest", manifest, "--out", split,
                          "--embeddings-npz", work / "vectors.npz", "--images-dir", work / "images",
                          "--use-shrinkage-zca", "--val-ratio", ".1", "--eval-ratio", ".1", *opts)
        self.assertTrue(result["whitening"]["applied"])
        self.assertEqual(result["exact_duplicates_removed"], 1)
        self.assertTrue(all(result["split_counts"].values()))
        self.assertTrue(result["leakage_check"]["passed"])
        self.assertEqual(result["leakage_check"]["cluster_overlap"], [])
        self.assertEqual(result["leakage_check"]["shoot_overlap"], [])
        self.assertEqual(digest(split), result["output_manifest_sha256"])
        records = read_jsonl(split)
        self.assertEqual(len(records), 60)
        assigned = {}
        for row in records:
            for key in [row["shoot_id"], row["sha256"], *row["identity_cluster_ids"]]:
                self.assertEqual(assigned.setdefault(key, row["split"]), row["split"])
        self.assertEqual(assigned["shoot_000000"], "community_eval")
        self.assertEqual(assigned["shoot_000001"], assigned["shoot_000002"])
        for group in (None, "train"):
            weights = [r["sample_weight"] for r in records if r["sample_type"] == "positive"
                       and (group is None or r["split"] == group)]
            self.assertAlmostEqual(sum(weights) / len(weights), 1.)
            self.assertLess(min(weights), max(weights))
        self.cli(optimized, "lint", "--manifest", split)
        return split

    def _audit(self, optimized, work, split):
        report, md = work / "report.json", work / "report.md"
        result = self.cli(optimized, "audit", "--manifest", split, "--report-json", report, "--report-md", md)
        self.assertEqual(result, json.loads(report.read_bytes()))
        self.assertIn("有效占比", md.read_text(encoding="utf-8"))
        self.assertNotIn(b"\r", md.read_bytes())
        self.assertGreaterEqual(result["effective_stats"]["distinct_neg_categories"], 8)
        skew = ["audit", "--manifest", split, "--neg-repeat", "3.0"]
        failure = self.cli(optimized, *skew, code=15)
        self.assertEqual(failure["error_code"], "POLICY_VIOLATION")
        self.assertIn("hard_negative_share", str(failure["details"]["violations"]))
        advisory = self.cli(optimized, *skew, "--no-fail-on-violation")
        self.assertFalse(advisory["ok"])
        self.assertEqual(advisory["violations"], failure["details"]["violations"])

    def _export(self, optimized, work, split):
        hashes = []
        for fmt, profile in (("yolo", "full"), ("yolo", "head_eye"), ("coco", "full")):
            out = work / (fmt + profile)
            self.cli(optimized, "export", "--manifest", split, "--images-dir", work / "images",
                     "--format", fmt, "--class-profile", profile, "--out", out)
            checksum = out / "release_manifest.sha256"
            paths = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p != checksum)
            expected = "".join(f"{digest(out / p)}  {p}\n" for p in paths)
            self.assertEqual(checksum.read_bytes(), expected.encode("utf-8"))
            hashes.append(digest(checksum))
            self.assertEqual(len(list((out / "images").rglob("*.jpg"))), 60)
            if fmt == "yolo":
                label = out / "labels/community_eval/shoot_000000_0001.txt"
                classes = [line.split()[0] for line in label.read_text().splitlines()]
                self.assertEqual(classes, list("01212" if profile == "full" else "0101"))
            else:
                data = json.loads((out / "annotations/instances_community_eval.json").read_bytes())
                self.assertTrue(any(ann["truncated"] for ann in data["annotations"]))
                imported = work / "roundtrip.jsonl"
                self.cli(optimized, "import", "--format", "coco", "--manifest", split,
                         "--source", out / "annotations/instances_community_eval.json", "--out", imported)
                self.cli(optimized, "lint", "--manifest", imported, "--strict-l2-scrubbed")
        return hashes

    def test_prelabel_cli_and_review_flags(self):
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (160, 96)).save(self.images / "原片.jpg", exif=exif)
        classes = self.root / "classes.txt"
        classes.write_bytes(b"head\neye\n")
        labels = self.root / "labels"
        labels.mkdir()
        (labels / "原片.txt").write_bytes(b"0 .25 .5 .25 .5")
        result = self.cli(False, "ingest", "--input", self.images, "--out", self.out,
                          "--shoot-id", "shoot_abc123", "--consent", L2, "--scene", "convention_indoor",
                          "--with-labels", labels, "--label-format", "yolo", "--classes-file", classes,
                          "--label-source", "auto_model", "--labels-oriented-as", "raw")
        path = Path(result["manifest_path"])
        rec, = read_jsonl(path)
        self.assertEqual(rec["annotations"][0]["bbox_xyxy"], [.25, .125, .75, .375])
        self.assertEqual(rec["label_source"], "auto_model")
        self.assertEqual(self.cli(False, "lint", "--manifest", path)["warnings"], [])
        for flag, code in (("--strict-reviewed", "DRAFT_AUTO_UNREVIEWED"), ("--strict-l2-scrubbed", "L2_UNSCRUBBED")):
            self.assertEqual(self.cli(False, "lint", "--manifest", path, flag, code=13)["errors"][0]["code"], code)
        (labels / (rec["image_id"] + ".txt")).write_bytes(b"0 .5 .25 .5 .25")
        self.cli(True, "import", "--manifest", path, "--source", labels, "--format", "yolo",
                 "--classes-file", classes, "--review-status", "approved", "--label-source", "imported",
                 "--out", self.source)
        self.assertEqual(read_jsonl(self.source)[0]["label_source"], "imported")
        self.cli(True, "lint", "--manifest", self.source, "--strict-reviewed")

    def test_crowd_threshold_and_profile_skip_flags(self):
        rec = sample() | {"consent_tier": L2, "privacy_scrubbed": False, "privacy_status": "no_bystander",
                          "identity_cluster_ids": ["anon_c0001"]}
        image = self.images / rec["file_name"]
        Image.new("RGB", (160, 96)).save(image)
        rec["sha256"] = digest(image)
        body = sample() | {"image_id": "img_0002", "file_name": "img_0002.jpg",
                           "identity_cluster_ids": [f"anon_c{i:04d}" for i in range(1, 6)]}
        body["annotations"][0]["category"] = "body"
        write_jsonl_atomic(self.source, [rec, body])
        split = self.root / "split.jsonl"
        args = ("split-dedup", "--manifest", self.source, "--out", split)
        self.cli(False, *args, "--crowd-cluster-threshold", "-1", code=15)
        default = self.cli(False, *args)
        disabled = self.cli(True, *args, "--crowd-cluster-threshold", "0")
        self.assertEqual(default["leakage_check"]["crowd_bridge_images_ignored"], 1)
        self.assertEqual(disabled["leakage_check"]["crowd_bridge_images_ignored"], 0)
        args = ("export", "--manifest", split, "--images-dir", self.images, "--out", self.out,
                "--class-profile", "head_eye", "--strict-l2-scrubbed")
        self.assertIn("--skip-empty-profile-positives", self.cli(False, *args, code=13)["hint"])
        report = self.cli(True, *args, "--skip-empty-profile-positives")
        self.assertEqual((report["exported_images"], report["skipped_empty_profile_positives"]), (1, 1))

    def test_workflow_and_optimized_parity(self):
        results = []
        for optimized in (False, True):
            with self.subTest(optimized=optimized):
                work = self.root / ("optimized" if optimized else "standard")
                (work / "images").mkdir(parents=True)
                records = self._shoots(optimized, work)
                manifest = self._label(optimized, work, records)
                split = self._split(optimized, work, manifest)
                self._audit(optimized, work, split)
                hashes = self._export(optimized, work, split)
                kept = work / "kept.jsonl"
                receipt = self.cli(optimized, "withdraw", "--manifest", split, "--out", kept,
                                   "--shoot-id", "shoot_000000,shoot_000001", "--shoot-id", "shoot_000002")
                self.assertEqual(receipt["removed_count"], 15)
                self.assertEqual(read_jsonl(kept), [r for r in read_jsonl(split)
                                                   if r["shoot_id"] not in receipt["removed_shoot_ids"]])
                self.cli(optimized, "lint", "--manifest", kept, "--images-dir", work / "images",
                         "--strict-l2-scrubbed")
                results.append([digest(manifest), digest(split), *hashes, digest(kept)])
        if len(results) == 2:
            self.assertEqual(*results)


class RejectionTests(Fixtures):
    def test_consent_and_third_eye_parity(self):
        rec = sample()
        for i in range(2, 5):
            rec["annotations"].append({"ann_id": i, "category": "eye", "instance_id": 1,
                                       "parent_ann_id": 1, "bbox_xyxy": [.2, .2, .3, .3]})
        write_jsonl_atomic(self.source, [rec])
        for optimized in (False, True):
            for args in ([], ["--consent", "L3"], ["--consent", "L3", "--consent", L1]):
                result = self.cli(optimized, "ingest", "--input", self.images, "--out", self.out,
                                  "--shoot-id", "shoot_000001", *args, code=10)
                self.assertEqual(result["error_code"], "CONSENT_REQUIRED")
                self.assertFalse(self.out.exists())
            result = self.cli(optimized, "lint", "--manifest", self.source, code=13, prefix=True)
            self.assertIn("TOO_MANY_EYES", {issue["code"] for issue in result["errors"]})

    def test_parser_and_studio_json(self):
        self.cli(False, "export", "--unknown", code=2)
        rejected = self.cli(False, "studio", "--manifest", self.source, "--no-open", code=2)
        self.assertEqual(rejected["error_code"], "INVALID_ARGUMENT")
        self.assertIn("--manifest", rejected["message"])
        help_text = self.cli(True, "studio", "--help")["help"]
        for flag in ("--no-open", "--manifest", "--port", "--qc-hints", "--images-dir", "--policy", "--json"):
            self.assertIn(flag, help_text)
        self.assertIn("--no-fail-on-violation", self.cli(False, "audit", "--help")["help"])
        self.source.write_bytes(b"\xff")
        self.cli(False, "lint", "--manifest", self.source, code=13)
        self.source.write_text('{"image_id":NaN}', encoding="utf-8")
        self.cli(False, "lint", "--manifest", self.source, code=13)
        self.cli(False, "audit", "--manifest", self.source, "--style-multiplier", "typo=3", code=15)

    def test_unknown_fields_cannot_bypass_lint(self):
        write_jsonl_atomic(self.source, [sample() | {"unknown": True}])
        with self.assertRaises(SchemaValidationError):
            run_split_dedup(self.source, self.out)
        with self.assertRaises(SchemaValidationError):
            withdraw_shoot(self.source, self.out, shoot_ids=["shoot_123456"])
        with self.assertRaises(SchemaValidationError):
            export_dataset(self.source, self.images, self.out)
        self.assertFalse(self.out.exists())

    def test_cli_training_review_gates(self):
        rec = sample()
        image = self.images / rec["file_name"]
        Image.new("RGB", (160, 96)).save(image)
        rec.update(sha256=digest(image), consent_tier=L2, privacy_scrubbed=False, review_status="draft_auto")
        rejected = rec | {"image_id": "img_0000", "file_name": "img_0000.jpg",
                          "review_status": "rejected", "annotations": []}
        split = self.root / "split.jsonl"
        commands = [
            ("split-dedup", "--images-dir", self.images, "--out", split),
            ("audit", "--no-fail-on-violation"),
            ("export", "--images-dir", self.images, "--out", self.out),
        ]
        write_jsonl_atomic(self.source, [rejected, rec])
        for cmd in commands:
            result = self.cli(False, *cmd, "--manifest", self.source, code=13)
            self.assertEqual(result["details"]["code"], "DRAFT_AUTO_UNREVIEWED")
        self.assertFalse(self.out.exists() or split.exists())
        rec["review_status"] = "approved"
        write_jsonl_atomic(self.source, [rejected, rec])
        for cmd in commands:
            result = self.cli(True, *cmd, "--manifest", self.source)
            self.assertEqual(result["excluded_rejected_count"], 1)
            if cmd[0] == "split-dedup":
                self.assertEqual((result["input_count"], result["output_count"]), (2, 1))
                self.assertEqual(result["exact_duplicates_removed"], 0)
                self.assertEqual([r["image_id"] for r in read_jsonl(split)], [rec["image_id"]])
        strict = self.cli(True, *commands[-1], "--manifest", self.source, "--strict-l2-scrubbed", code=13)
        self.assertEqual(strict["details"]["code"], "L2_UNSCRUBBED")

    def test_export_requires_review_and_preserves_unrelated_output(self):
        rec = sample()
        image = self.images / rec["file_name"]
        Image.new("RGB", (160, 96)).save(image)
        rec.update(sha256=digest(image), consent_tier=L2)
        write_jsonl_atomic(self.source, [rec])
        with self.assertRaises(SchemaValidationError):
            export_dataset(self.source, self.images, self.out, strict_l2_scrubbed=True)
        self.out.mkdir()
        sentinel = self.out / "other"
        sentinel.write_bytes(b"preserve")
        write_jsonl_atomic(self.source, [rec | {"privacy_scrubbed": True}])
        with self.assertRaises(PathSafetyError):
            export_dataset(self.source, self.images, self.out)
        self.assertEqual(sentinel.read_bytes(), b"preserve")
        image.write_bytes(b"changed")
        with self.assertRaises(ImageIntegrityError):
            run_split_dedup(self.source, self.root / "split.jsonl", images_dir=self.images)

    def test_windows_names_and_directory_rollback(self):
        for name in ("con.extra.jpg", "com1.xyz.png", "abc:stream.jpg", "aa?.jpg"):
            with self.subTest(name=name), self.assertRaises(PathSafetyError):
                validate_portable_filename(name)
        stage = self.root / "stage"
        stage.mkdir()
        self.out.mkdir()
        (self.out / "old").write_bytes(b"old")
        replace = os.replace

        def fail_stage(src, dst):
            if src == stage:
                raise PermissionError("synthetic lock")
            replace(src, dst)

        with patch("openfurryaf_data.contracts.os.replace", side_effect=fail_stage):
            with self.assertRaises(PermissionError):
                atomic_stage_commit_dir(stage, self.out)
        self.assertEqual((self.out / "old").read_bytes(), b"old")
        self.assertFalse(list(self.root.glob(".output.bak.*")))

    def test_redirected_output_root(self):
        raw = self.root / "raw"
        raw.mkdir()
        Image.new("RGB", (160, 96)).save(raw / "image.jpg")
        try:
            self.out.symlink_to(self.images, target_is_directory=True)
        except OSError as exc:
            self.skipTest(str(exc))
        with self.assertRaises(PathSafetyError):
            ingest_shoot(raw, self.out, shoot_id="shoot_000001", consent_tier=L1,
                         scene_tags=["convention_indoor"])
        self.assertEqual(list(self.images.iterdir()), [])

    def test_unexpected_json_and_human_errors(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            with patch("openfurryaf_data.cli._run", side_effect=RuntimeError("模拟错误")):
                code = main(["--json", "lint", "--manifest", str(self.source)])
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(stdout.getvalue())["error_code"], "UNEXPECTED_ERROR")
            self.assertEqual(stderr.getvalue(), "")
            stdout.seek(0)
            stdout.truncate()
            self.assertEqual(main(["lint", "--manifest", str(self.source)]), 13)
            self.assertEqual(stdout.getvalue(), "")
            self.assertIn("清单", stderr.getvalue())

    def test_annotation_and_file_identity(self):
        rec = sample()
        write_jsonl_atomic(self.source, [rec])
        write_json(self.root / "img_0001.json", {"imagePath": "other.jpg", "shapes": [
            {"shape_type": "rectangle", "points": [[10, 10], [50, 50]], "label": "head"},
        ]})
        with self.assertRaisesRegex(SchemaValidationError, "imagePath"):
            import_xanylabeling(self.source, self.root, self.out)
        rec["annotations"].append(rec["annotations"][0] | {"ann_id": 2})
        write_jsonl_atomic(self.source, [rec])
        self.assertIn("DUPLICATE_HEAD_INSTANCE", {i["code"] for i in lint_manifest(self.source)["errors"]})

    def test_stored_clusters_and_audit_scope(self):
        first = sample() | {"identity_cluster_ids": ["anon_c0012"]}
        other = first | {"image_id": "img_0002", "file_name": "img_0002.jpg", "sha256": "b" * 64,
                         "shoot_id": "shoot_000002"}
        write_jsonl_atomic(self.source, [first, other])
        result = run_split_dedup(self.source, self.out)
        self.assertEqual(result["cluster_sizes"], {"anon_c0012": 2})
        self.assertEqual(len({r["split"] for r in read_jsonl(self.out)}), 1)
        self.assertEqual(audit_manifest(self.source, split_filter="val")["record_count"], 0)
        write_jsonl_atomic(self.source, [first, other | {"sha256": first["sha256"], "split": "val"}])
        report = audit_manifest(self.source)
        self.assertEqual(report["record_count"], 1)
        self.assertEqual(report["leakage_check"]["sha256_overlap"], [first["sha256"]])
        with self.assertRaises(PathSafetyError):
            audit_manifest(self.source, report_json_path=self.source)

    def test_metadata_and_truncated_png_rejected_even_with_matching_hashes(self):
        rec = sample()
        image = self.images / rec["file_name"]
        Image.new("RGB", (160, 96)).save(image, icc_profile=b"synthetic")
        png = image.with_suffix(".png")
        Image.new("RGB", (160, 96)).save(png)
        png.write_bytes(png.read_bytes()[:-2])
        for path, expected in ((image, "METADATA_REMAINS"), (png, "IMAGE_CORRUPT")):
            write_jsonl_atomic(self.source, [rec | {"file_name": path.name, "sha256": digest(path)}])
            issues = lint_manifest(self.source, images_dir=self.images)["errors"]
            self.assertIn(expected, {issue["code"] for issue in issues})
            with self.assertRaises(ImageIntegrityError):
                export_dataset(self.source, self.images, self.out)
            self.assertFalse(self.out.exists())


class RepositoryTests(unittest.TestCase):
    def test_no_bare_asserts(self):
        failures = []
        for folder in ("src", "tests"):
            paths = list((ROOT / folder).rglob("*.py"))
            self.assertTrue(paths)
            for path in paths:
                tree = ast.parse(path.read_bytes(), filename=str(path))
                failures.extend((str(path.relative_to(ROOT)), node.lineno) for node in ast.walk(tree)
                                if isinstance(node, ast.Assert))
        self.assertEqual(failures, [])
