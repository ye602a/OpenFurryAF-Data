"""Synthetic provider, visual grouping and split regression cases."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from openfurryaf_data.contracts import read_jsonl, write_jsonl_atomic
from openfurryaf_data.errors import PolicyViolationError, ProviderSpiError, SchemaValidationError
from openfurryaf_data.provider_spi import load_embeddings_npz, load_qc_hints_jsonl
from openfurryaf_data.split_dedup import (
    apply_shrinkage_zca, extract_lightweight_fingerprint, run_split_dedup,
)


def _record(index, shoot, positive=True):
    key = f"img_{index:04d}"
    return {
        "schema_version": "0.1", "image_id": key, "shoot_id": f"shoot_{shoot:06d}",
        "file_name": key + ".png", "sha256": hashlib.sha256(key.encode()).hexdigest(),
        "width": 128, "height": 64, "orientation": "landscape", "consent_tier": "L1_dual_consent",
        "scene_tags": ["outdoor_natural"], "sample_type": "positive" if positive else "hard_negative",
        "neg_category": None if positive else "real_dog",
        "annotations": [{"category": "head", "ann_id": 1, "instance_id": 1,
                         "bbox_xyxy": [0.0, 0.0, 0.5, 1.0]}] if positive else [],
    }


class ProviderAndSplitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.npz = self.root / "features.npz"
        self.source = self.root / "source.jsonl"
        self.output = self.root / "out.jsonl"

    def test_npz_unit_norm_and_extreme_finite_values(self):
        np.savez(self.npz, item_keys=["img_0001", "img_0002#inst:2", "img_0003"],
                 embeddings=[[3.0, 4.0], [1e308, 0], [0, 1e-308]])
        vectors = load_embeddings_npz(self.npz)
        self.assertEqual(vectors["img_0001"].dtype, np.float64)
        np.testing.assert_allclose(list(vectors.values()), [[0.6, 0.8], [1, 0], [0, 1]])

    def test_npz_rejects_invalid_keys_shapes_and_vectors(self):
        key, vector = ["img_0001"], [[1.0, 0]]
        for keys, rows in [
            (np.array(key, dtype=object), vector), (key, np.array(vector, dtype=object)),
            (key, [[np.nan]]), (key, [[np.inf]]), (key, [[0.0]]), (["匿名编号"], vector),
            (["img_0001#inst:../1"], vector), (["img_0001#inst:0"], vector),
            (["img_0001#inst:１"], vector), (["path/img_0001"], vector), (key * 2, vector * 2),
            (key, vector * 2), ([key], vector), (key, [1.0]), (key, [[1]]), (key, [[]]),
            (key, [[1.0] * 3]), ([b"img_0001"], vector),
        ]:
            with self.subTest(keys=keys, rows=rows):
                np.savez(self.npz, item_keys=keys, embeddings=rows)
                with self.assertRaises(ProviderSpiError):
                    load_embeddings_npz(self.npz, max_dim=2)

    def test_npz_rejects_corrupt_container_and_missing_key(self):
        self.npz.write_bytes(b"PK\x03\x04broken")
        with self.assertRaises(ProviderSpiError):
            load_embeddings_npz(self.npz)
        np.savez(self.npz, embeddings=[[1.0]])
        with self.assertRaises(ProviderSpiError):
            load_embeddings_npz(self.npz)

    def test_review_hints(self):
        good = {"image_id": "img_0001", "hint_type": "missing_head", "message": "复核",
                "bbox_xyxy": [0.1, 0, 1, 0.3], "score": 0.5}
        write_jsonl_atomic(self.source, [good])
        self.assertEqual(load_qc_hints_jsonl(self.source), [good])
        for change in ({"hint_type": "other"}, {"hint_type": []}, {"extra": "field"},
                       {"score": np.nan}, {"score": True}, {"score": 1.1}, {"image_id": "目录/图片"},
                       {"bbox_xyxy": [0, 0, 0, 0]}, {"bbox_xyxy": [0, 0, 1, np.inf]}, {"message": 1}):
            with self.subTest(change=change):
                self.source.write_text(json.dumps(good | change), encoding="utf-8")
                with self.assertRaises(ProviderSpiError):
                    load_qc_hints_jsonl(self.source)

    def test_zca_guards(self):
        matrix = np.random.default_rng(43).normal(1, 1e-5, (12, 8))
        for n, reason in ((7, "below_min_samples"), (12, "low_dispersion_guard")):
            result, diag = apply_shrinkage_zca(matrix[:n])
            self.assertFalse(diag["applied"])
            self.assertEqual(diag["reason"], reason)
            np.testing.assert_allclose(result, matrix[:n] / np.linalg.norm(matrix[:n], axis=1)[:, None])
        self.assertLess(diag["raw_distance_p90"], 0.03)

    def test_zca_removes_shared_bias_for_wide_and_narrow_inputs(self):
        for d in (3, 32):
            matrix = np.zeros((10, d))
            matrix[:, 0] = 4
            matrix[:5, 1] = 1
            matrix[5:, 2] = 1
            raw = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
            self.assertGreater(raw[0] @ raw[5], 0.9)
            whitened, diag = apply_shrinkage_zca(matrix)
            self.assertTrue(diag["applied"])
            self.assertGreater(whitened[0] @ whitened[4], 0.99)
            self.assertLess(whitened[0] @ whitened[5], -0.99)
            np.testing.assert_allclose(np.linalg.norm(whitened, axis=1), 1)

    def test_fingerprint_uses_normalized_head_crop(self):
        records = [_record(i, i) for i in range(2)]
        for i, rec in enumerate(records):
            pixels = np.zeros((64, 128, 3), dtype=np.uint8)
            pixels[:, :64, 0] = 255
            pixels[:, 64:, 1 + i] = 255
            path = self.root / rec["file_name"]
            Image.fromarray(pixels).save(path)
            rec["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        vec = extract_lightweight_fingerprint(path)
        self.assertEqual(vec.dtype, np.float64)
        self.assertAlmostEqual(np.linalg.norm(vec), 1)
        with self.assertRaises(SchemaValidationError):
            extract_lightweight_fingerprint(path, [0, 0, 1.1, 1])
        write_jsonl_atomic(self.source, records)
        report = run_split_dedup(self.source, self.output, images_dir=self.root)
        self.assertEqual(report["cluster_sizes"], {"anon_c0001": 2})

    def test_shoot_only_and_exact_dedup(self):
        first, later = _record(1, 1), _record(2, 2)
        later["sha256"] = first["sha256"]
        write_jsonl_atomic(self.source, [later, first])
        report = run_split_dedup(self.source, self.output)
        self.assertEqual(report["clustering_mode"], "shoot_only")
        self.assertEqual(report["exact_duplicates_removed"], 1)
        self.assertEqual(read_jsonl(self.output)[0]["image_id"], first["image_id"])
        with self.assertRaises(PolicyViolationError):
            run_split_dedup(self.source, self.output, lock_eval_shoots=[later["shoot_id"]])

    def test_transitive_multicharacter_isolation_and_locked_eval(self):
        records = [_record(i, i) for i in range(12)] + [_record(i + 12, i, False) for i in range(12)]
        records[1]["annotations"].append({"category": "head", "ann_id": 2, "instance_id": 2,
                                          "bbox_xyxy": [0.5, 0, 1, 1]})
        keys = [r["image_id"] for r in records[:12]]
        keys[1] += "#inst:1"
        keys.append("img_0001#inst:2")
        vectors = np.eye(13)
        vectors[1] = vectors[0]
        vectors[-1] = vectors[2]
        np.savez(self.npz, item_keys=keys, embeddings=vectors)
        write_jsonl_atomic(self.source, records)
        report = run_split_dedup(self.source, self.output, embeddings_npz=self.npz,
                                 lock_eval_shoots=["shoot_000011"])
        self.assertTrue(report["leakage_check"]["passed"])
        self.assertTrue(all(report["split_counts"].values()))
        seen = {}
        for rec in read_jsonl(self.output):
            for key in [rec["shoot_id"], *rec["identity_cluster_ids"]]:
                self.assertEqual(seen.setdefault(key, rec["split"]), rec["split"])
        self.assertEqual(seen["shoot_000000"], seen["shoot_000002"])
        self.assertEqual(seen["shoot_000011"], "community_eval")
        expected = self.output.read_bytes()
        write_jsonl_atomic(self.source, reversed(records))
        run_split_dedup(self.source, self.output, embeddings_npz=self.npz,
                        lock_eval_shoots=["shoot_000011"])
        self.assertEqual(self.output.read_bytes(), expected)
        with self.assertRaises(PolicyViolationError):
            run_split_dedup(self.source, self.output, embeddings_npz=self.npz,
                            lock_eval_shoots=["shoot_000000"])
        self.assertEqual(self.output.read_bytes(), expected)

    def test_crowd_bridge_does_not_join_thirty_shoots_or_bypass_shoot_lock(self):
        ids = [f"anon_c{i:04d}" for i in range(30)]
        crowd = _record(31, 31) | {"identity_cluster_ids": ids}
        solos = [_record(i, i) | {"identity_cluster_ids": [cid]} for i, cid in enumerate(ids)]
        records = [crowd, _record(32, 31, False), *solos]
        write_jsonl_atomic(self.source, records)
        opts = dict(lock_eval_shoots=[crowd["shoot_id"]], eval_ratio=0, val_ratio=.2)
        result = run_split_dedup(self.source, self.output, **opts)
        check = result["leakage_check"]
        self.assertEqual(check["crowd_bridge_images_ignored"], 1)
        self.assertEqual(check["crowd_cluster_overlap"], ids)
        self.assertEqual(check["cluster_overlap"], [])
        self.assertEqual(check["shoot_overlap"], [])
        self.assertTrue(all(result["split_counts"].values()))
        self.assertEqual(result["split_counts"]["community_eval"], 2)
        for threshold in (0, 31):
            with self.assertRaises(PolicyViolationError):
                run_split_dedup(self.source, self.output, crowd_cluster_threshold=threshold, **opts)
        records.append(_record(33, 31) | {"identity_cluster_ids": ids[:4]})
        write_jsonl_atomic(self.source, records)
        with self.assertRaises(PolicyViolationError):
            run_split_dedup(self.source, self.output, **opts)

    def test_crowd_threshold_and_mean_subject_weight(self):
        ids = [f"anon_c{i:04d}" for i in range(30)]
        records = [_record(i, 1) | {"identity_cluster_ids": ids[:1]} for i in range(24)]
        records.append(_record(24, 1) | {"identity_cluster_ids": ids})
        records.append(_record(25, 1) | {"identity_cluster_ids": ["anon_c0030"]})
        write_jsonl_atomic(self.source, records)
        for threshold in (-1, True, 1.5, None):
            with self.subTest(threshold=threshold), self.assertRaises(PolicyViolationError):
                run_split_dedup(self.source, self.output, crowd_cluster_threshold=threshold)
        for threshold, ignored in ((0, 0), (30, 1)):
            report = run_split_dedup(self.source, self.output, crowd_cluster_threshold=threshold)
            self.assertEqual(report["leakage_check"]["crowd_bridge_images_ignored"], ignored)
            self.assertEqual(report["leakage_check"]["crowd_cluster_overlap"], [])
            weights = [r["sample_weight"] for r in read_jsonl(self.output)]
            self.assertAlmostEqual(np.mean(weights), 1.)
            self.assertAlmostEqual(weights[0] / weights[-1], .35)
            self.assertAlmostEqual(weights[-2] / weights[-1], (.35 + 29) / 30)

    def test_frequency_floor_and_renormalization(self):
        records = [_record(i, i) for i in range(27)] + [_record(27, 0, False)]
        vectors = np.eye(3)[[0] * 24 + [1, 1, 2]]
        np.savez(self.npz, item_keys=[r["image_id"] for r in records[:-1]], embeddings=vectors)
        write_jsonl_atomic(self.source, records)
        run_split_dedup(self.source, self.output, embeddings_npz=self.npz, val_ratio=0, eval_ratio=0)
        rows = read_jsonl(self.output)
        weights = [r["sample_weight"] for r in rows if r["sample_type"] == "positive"]
        self.assertAlmostEqual(np.mean(weights), 1)
        self.assertAlmostEqual(weights[0] / weights[-1], 0.35)
        self.assertAlmostEqual(weights[-2] / weights[-1], 2 ** -0.35)
        self.assertEqual(rows[1]["sample_weight"], 1.0)

    def test_no_train_split_normalizes_all_and_uses_custom_threshold(self):
        records = [_record(i, i) for i in range(10)]
        write_jsonl_atomic(self.source, records)
        vectors = np.eye(10)
        vectors[1, :2] = (0.8, 0.6)
        np.savez(self.npz, item_keys=[r["image_id"] for r in records], embeddings=vectors)
        policy = self.root / "policy.json"
        policy.write_text(json.dumps({"identity_dedup": {"cosine_threshold": 0.79}}), encoding="utf-8")
        result = run_split_dedup(self.source, self.output, embeddings_npz=self.npz,
                                 policy_path=policy, val_ratio=0.7, eval_ratio=0.3)
        rows = read_jsonl(self.output)
        self.assertEqual(result["split_counts"], {"train": 0, "val": 7, "community_eval": 3})
        self.assertEqual(result["cluster_count"], 9)
        self.assertAlmostEqual(np.mean([r["sample_weight"] for r in rows]), 1)
        self.assertLess(rows[0]["sample_weight"], rows[-1]["sample_weight"])

    def test_weak_isolation_reports_overlap_and_zca_guard(self):
        records = [_record(i, i) for i in range(8)]
        write_jsonl_atomic(self.source, records)
        np.savez(self.npz, item_keys=[r["image_id"] for r in records], embeddings=np.ones((8, 2)))
        result = run_split_dedup(self.source, self.output, embeddings_npz=self.npz,
                                 strong_cross_shoot_isolation=False, use_shrinkage_zca=True)
        self.assertEqual(result["leakage_check"]["cluster_overlap"], ["anon_c0001"])
        self.assertEqual(result["leakage_check"]["shoot_overlap"], [])
        self.assertEqual(result["whitening"]["reason"], "low_dispersion_guard")

    def test_incomplete_provider_cannot_silently_skip_positive(self):
        write_jsonl_atomic(self.source, [_record(1, 1)])
        np.savez(self.npz, item_keys=["img_0002"], embeddings=[[1.0]])
        with self.assertRaises(ProviderSpiError):
            run_split_dedup(self.source, self.output, embeddings_npz=self.npz)
        self.assertFalse(self.output.exists())
