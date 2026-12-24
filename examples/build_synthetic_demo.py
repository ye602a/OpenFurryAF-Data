"""Generate a 100% synthetic, zero-real-photo demo workspace for OpenFurryAF-Data.

Lets newcomers and camera developers experience `ofaf studio` (multi-model overlay,
L2 bystander mosaic, grid view, hard negatives), `ofaf lint`, and `ofaf export`
in 30 seconds without accessing any real Tier-2 fursuit photos.
"""

from __future__ import annotations

import argparse
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from openfurryaf_data.errors import PathSafetyError
from openfurryaf_data.contracts import (
    atomic_write_bytes,
    atomic_write_text_lf,
    check_output_dir,
    compute_sha256_bytes,
    write_jsonl_atomic,
)


def _draw_stylized_subject(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    body_box: tuple[float, float, float, float],
    head_box: tuple[float, float, float, float],
    eye_boxes: list[tuple[float, float, float, float]],
    accent: tuple[int, int, int],
) -> None:
    bx1, by1, bx2, by2 = [int(v * s) for v, s in zip(body_box, (w, h, w, h))]
    hx1, hy1, hx2, hy2 = [int(v * s) for v, s in zip(head_box, (w, h, w, h))]
    draw.rounded_rectangle([bx1, by1, bx2, by2], radius=24, fill=accent, outline=(240, 240, 245), width=3)
    # Ears
    ear_w = max(14, (hx2 - hx1) // 4)
    ear_h = max(18, (hy2 - hy1) // 3)
    draw.polygon([(hx1 + 8, hy1 + 14), (hx1 + ear_w, max(0, hy1 - ear_h)), (hx1 + ear_w * 2, hy1 + 10)], fill=accent)
    draw.polygon([(hx2 - 8, hy1 + 14), (hx2 - ear_w, max(0, hy1 - ear_h)), (hx2 - ear_w * 2, hy1 + 10)], fill=accent)
    # Head
    draw.ellipse([hx1, hy1, hx2, hy2], fill=(242, 236, 228), outline=(42, 46, 56), width=3)
    # Eyes
    for ex1, ey1, ex2, ey2 in eye_boxes:
        p = [int(ex1 * w), int(ey1 * h), int(ex2 * w), int(ey2 * h)]
        draw.ellipse(p, fill=(36, 42, 54), outline=(255, 255, 255), width=2)
        cx = (p[0] + p[2]) // 2
        cy = (p[1] + p[3]) // 2
        draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(120, 215, 255))


def _save_jpeg(img: Image.Image, path: Path) -> bytes:
    img.info.clear()
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    data = buf.getvalue()
    atomic_write_bytes(path, data)
    return data


def _make_bg(w: int, h: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(1, h - 1)
        color = tuple(int(top[i] * (1.0 - t) + bottom[i] * t) for i in range(3))
        draw.line([(0, y), (w, y)], fill=color)
    return img


def build_demo(out_dir: Path) -> dict[str, object]:
    check_output_dir(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("体验数据需要新建或空的输出目录，以免覆盖已有文件。")
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    w, h = 1280, 854
    shoot_id = "shoot_demo0001"

    specs = [
        {
            "id": f"{shoot_id}_0001",
            "title": "Solo Kemono Studio",
            "bg": ((28, 36, 52), (58, 66, 84)),
            "consent": "L1_dual_consent",
            "privacy_status": None,
            "sample_type": "positive",
            "neg_category": None,
            "style": ["kemono"],
            "scene": ["studio_or_commission"],
            "review_status": "draft_auto",
            "subjects": [
                ((0.28, 0.14, 0.72, 0.92), (0.37, 0.16, 0.63, 0.50), [(0.42, 0.28, 0.48, 0.36), (0.52, 0.28, 0.58, 0.36)], (188, 72, 92)),
            ],
        },
        {
            "id": f"{shoot_id}_0002",
            "title": "Multi-Suit Group (2 Characters)",
            "bg": ((34, 52, 42), (76, 98, 72)),
            "consent": "L1_dual_consent",
            "privacy_status": None,
            "sample_type": "positive",
            "neg_category": None,
            "style": ["kemono", "western_toony"],
            "scene": ["outdoor_natural", "multi_character_group"],
            "review_status": "draft_auto",
            "subjects": [
                ((0.12, 0.18, 0.46, 0.90), (0.20, 0.20, 0.38, 0.48), [(0.24, 0.30, 0.28, 0.37), (0.30, 0.30, 0.34, 0.37)], (76, 134, 196)),
                ((0.52, 0.16, 0.88, 0.92), (0.60, 0.18, 0.80, 0.48), [(0.65, 0.29, 0.69, 0.36), (0.72, 0.29, 0.76, 0.36)], (214, 146, 62)),
            ],
        },
        {
            "id": f"{shoot_id}_0003",
            "title": "L2 Convention Scene (Test Mosaic M)",
            "bg": ((40, 32, 62), (24, 24, 34)),
            "consent": "L2_public_scrubbed",
            "privacy_status": "unchecked",
            "sample_type": "positive",
            "neg_category": None,
            "style": ["kig"],
            "scene": ["convention_indoor", "low_light_stage"],
            "review_status": "draft_auto",
            "bystander": (0.78, 0.22, 0.88, 0.38),
            "subjects": [
                ((0.20, 0.16, 0.62, 0.92), (0.30, 0.18, 0.52, 0.48), [(0.35, 0.29, 0.40, 0.36), (0.43, 0.29, 0.48, 0.36)], (146, 98, 198)),
            ],
        },
        {
            "id": f"{shoot_id}_0004",
            "title": "Border Truncated Side Profile",
            "bg": ((48, 56, 68), (88, 96, 108)),
            "consent": "L1_dual_consent",
            "privacy_status": None,
            "sample_type": "positive",
            "neg_category": None,
            "style": ["realistic"],
            "scene": ["outdoor_natural", "closeup_portrait"],
            "review_status": "draft_auto",
            "truncated": True,
            "subjects": [
                ((0.00, 0.08, 0.56, 0.94), (0.00, 0.10, 0.36, 0.52), [(0.20, 0.26, 0.28, 0.35)], (128, 110, 92)),
            ],
        },
        {
            "id": f"{shoot_id}_0005",
            "title": "Distant Back/Wide Body-Only Shot",
            "bg": ((38, 68, 92), (110, 140, 152)),
            "consent": "L1_dual_consent",
            "privacy_status": None,
            "sample_type": "positive",
            "neg_category": None,
            "style": ["mixed"],
            "scene": ["outdoor_natural", "distant_wide"],
            "review_status": "draft_auto",
            "body_only": True,
            "subjects": [
                ((0.42, 0.36, 0.58, 0.78), (0.46, 0.37, 0.54, 0.48), [], (88, 156, 142)),
            ],
        },
        {
            "id": f"{shoot_id}_0006",
            "title": "Hard Negative (Paw / Prop Only)",
            "bg": ((52, 44, 38), (82, 72, 62)),
            "consent": "L1_dual_consent",
            "privacy_status": None,
            "sample_type": "hard_negative",
            "neg_category": "fursuit_non_head_part",
            "style": [],
            "scene": ["studio_or_commission"],
            "review_status": "draft_auto",
            "subjects": [],
        },
    ]

    records = []
    model_overlay = []
    for spec in specs:
        img = _make_bg(w, h, spec["bg"][0], spec["bg"][1])
        draw = ImageDraw.Draw(img)
        if spec.get("bystander"):
            bx1, by1, bx2, by2 = [int(v * s) for v, s in zip(spec["bystander"], (w, h, w, h))]
            draw.ellipse([bx1, by1, bx2, by2], fill=(224, 192, 168), outline=(120, 96, 84), width=2)
            draw.text((bx1, max(8, by1 - 20)), "MOCK BYSTANDER", fill=(255, 210, 120))
        if spec["sample_type"] == "hard_negative":
            draw.ellipse([480, 320, 800, 620], fill=(220, 170, 130), outline=(90, 60, 40), width=4)
            for cx in (540, 620, 700, 760):
                draw.ellipse([cx - 32, 260, cx + 32, 340], fill=(235, 190, 155), outline=(90, 60, 40), width=3)

        anns = []
        model_anns = []
        ann_id = 1
        for inst_idx, (body_b, head_b, eye_bs, color) in enumerate(spec["subjects"], 1):
            _draw_stylized_subject(draw, w, h, body_b, head_b, eye_bs, color)
            body_id = ann_id
            anns.append({
                "ann_id": body_id,
                "category": "body",
                "bbox_xyxy": list(body_b),
                "instance_id": inst_idx,
                "parent_ann_id": None,
            })
            # Slightly jittered mock model prediction for visual overlay comparison
            model_anns.append({
                "ann_id": body_id,
                "category": "body",
                "bbox_xyxy": [max(0.0, body_b[0] - 0.01), max(0.0, body_b[1] - 0.01), min(1.0, body_b[2] + 0.01), min(1.0, body_b[3] + 0.01)],
                "instance_id": inst_idx,
                "parent_ann_id": None,
            })
            ann_id += 1

            if spec.get("body_only"):
                continue

            head_id = ann_id
            head_rec = {
                "ann_id": head_id,
                "category": "head",
                "bbox_xyxy": list(head_b),
                "instance_id": inst_idx,
                "parent_ann_id": body_id,
            }
            if spec.get("truncated"):
                head_rec["truncated"] = True
            anns.append(head_rec)
            model_anns.append({
                "ann_id": head_id,
                "category": "head",
                "bbox_xyxy": [max(0.0, head_b[0] + 0.008), max(0.0, head_b[1] - 0.006), min(1.0, head_b[2] + 0.008), min(1.0, head_b[3] + 0.006)],
                "instance_id": inst_idx,
                "parent_ann_id": body_id,
            })
            ann_id += 1

            for eb in eye_bs:
                anns.append({
                    "ann_id": ann_id,
                    "category": "eye",
                    "bbox_xyxy": list(eb),
                    "instance_id": inst_idx,
                    "parent_ann_id": head_id,
                })
                model_anns.append({
                    "ann_id": ann_id,
                    "category": "eye",
                    "bbox_xyxy": [max(0.0, eb[0] - 0.005), max(0.0, eb[1] + 0.005), min(1.0, eb[2] + 0.005), min(1.0, eb[3] + 0.005)],
                    "instance_id": inst_idx,
                    "parent_ann_id": head_id,
                })
                ann_id += 1

        draw.text((24, 20), f"SYNTHETIC DEMO · {spec['title']}", fill=(245, 245, 250))
        file_name = f"{spec['id']}.jpg"
        raw_bytes = _save_jpeg(img, images_dir / file_name)
        sha = compute_sha256_bytes(raw_bytes)
        rec = {
            "schema_version": "0.1",
            "image_id": spec["id"],
            "file_name": file_name,
            "sha256": sha,
            "width": w,
            "height": h,
            "orientation": "landscape",
            "shoot_id": shoot_id,
            "consent_tier": spec["consent"],
            "privacy_scrubbed": False,
            "privacy_status": spec["privacy_status"],
            "sample_type": spec["sample_type"],
            "neg_category": spec["neg_category"],
            "style_tags": spec["style"],
            "scene_tags": spec["scene"],
            "review_status": spec["review_status"],
            "label_source": "imported",
            "annotations": anns,
        }
        records.append(rec)
        model_overlay.append({**rec, "annotations": model_anns, "label_source": "auto_model"})

    manifest_path = out_dir / "raw_manifest.jsonl"
    overlay_path = out_dir / "demo_model_overlay.jsonl"
    write_jsonl_atomic(manifest_path, records)
    write_jsonl_atomic(overlay_path, model_overlay)

    sums = [f"{compute_sha256_bytes(p.read_bytes())}  {p.relative_to(out_dir).as_posix()}"
            for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    atomic_write_text_lf(out_dir / "SHA256SUMS", "\n".join(sums) + "\n")
    return {
        "out_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "overlay_path": str(overlay_path),
        "image_count": len(records),
    }


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", newline="\n")
    parser = argparse.ArgumentParser(description="生成零真图、6 张纯合成 OpenFurryAF-Data 快速体验包。")
    parser.add_argument("--out", type=Path, required=True, help="输出目录（请放在仓库外，如 ../ofaf_synthetic_demo）。")
    args = parser.parse_args(argv)
    try:
        info = build_demo(args.out)
    except (OSError, ValueError, PathSafetyError) as exc:
        parser.error(str(exc))
    print(f"已生成 {info['image_count']} 张纯合成体验数据：{info['out_dir']}")
    print("直接运行以下命令体验中文工作台与多模型对照：")
    print(f"  ofaf studio --manifest \"{info['manifest_path']}\" --model-labels \"DemoModel={info['overlay_path']}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
