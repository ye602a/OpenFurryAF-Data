"""Command-line interface with one UTF-8 object per machine-readable response."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .contracts import (
    ALLOWED_LABEL_SOURCES, ALLOWED_REVIEW_STATUSES, ALLOWED_SPLITS, DEFAULT_MAX_EDGE, canonical_json_dumps,
)
from .errors import ConsentError, OfaError, PolicyViolationError, SchemaValidationError


class _Help(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def __init__(self, **kwargs):
        super().__init__(allow_abbrev=False, **kwargs)
        self.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                          help="仅输出一个 UTF-8 JSON 对象，可放在子命令前或后。")

    def error(self, message):
        raise OfaError(f"命令参数错误，{message}", error_code="INVALID_ARGUMENT",
                       hint=f"请运行 {self.prog} --help 查看参数。")

    def print_help(self, file=None):
        raise _Help(self.format_help())


def _parser() -> _Parser:
    parser = _Parser(prog="ofaf", description="脱敏、标注、切分、审计与导出数据集。")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help_text, *, out=None, policy=False):
        p = commands.add_parser(name, help=help_text, description=help_text)
        if name not in ("ingest", "gui", "desktop", "verify-watermark"):
            p.add_argument("--manifest", dest="manifest_path", required=True, type=Path)
        if out:
            p.add_argument("--out", dest=out, type=Path, required=True,
                           help="输出目录" if out == "output_dir" else "输出文件路径")
        if policy:
            p.add_argument("--policy", dest="policy_path", type=Path)
        return p

    p = command("ingest", "脱敏入库，每场使用独立的输出目录。", out="output_dir")
    p.add_argument("--input", dest="input_dir", required=True, type=Path)
    p.add_argument("--shoot-id", required=True)
    p.add_argument("--consent", action="append", nargs="?", help="须人工确认 L1_dual_consent 或 L2_public_scrubbed。")
    p.add_argument("--scene", action="append", help="至少一个场景，可重复或用逗号分隔。")
    p.add_argument("--style", action="append", help="可重复或用逗号分隔。")
    p.add_argument("--sample-type", choices=("positive", "hard_negative"), default="positive")
    p.add_argument("--neg-category")
    p.add_argument("--max-edge", type=int, default=DEFAULT_MAX_EDGE)
    p.add_argument("--include-raw", action="store_true", help="同时提取 RAW 最大内嵌 JPEG。")
    p.add_argument("--raw-min-long-edge", type=int, default=1280, help="RAW 内嵌图最低长边，默认 1280 像素。")
    p.add_argument("--workers", type=int, default=None,
                   help="并行处理线程数（1–32，默认自动取 CPU 核数上限 8）。")
    p.add_argument("--file-list", dest="file_list_path", type=Path,
                   help="可选 UTF-8 文件，每行一个待入库原片路径（相对 --input 或绝对路径）。")
    p.add_argument("--consent-ref-hash")
    p.add_argument("--jpeg-quality", type=int, default=92)
    p.add_argument("--strict-corrupt", action="store_true")
    p.add_argument("--with-labels", dest="with_labels_path", type=Path, help="原片对应的标注目录或 COCO 文件。")
    p.add_argument("--label-format", choices=("yolo", "coco", "xanylabeling"))
    p.add_argument("--classes-file", dest="classes_path", type=Path)
    p.add_argument("--label-source", choices=("imported", "auto_model"), default="imported")
    p.add_argument("--labels-oriented-as", choices=("transposed", "raw"), default="transposed")
    p.add_argument("--strict-ambiguous", action="store_true", help="眼框归属不明时中止入库。")

    p = command("withdraw", "从清单撤回场次，保留图片文件。", out="output_manifest_path")
    p.add_argument("--shoot-id", required=True, action="append", help="可重复或用逗号分隔。")

    p = command("import", "导入标注并检查父子框归属。", out="output_manifest_path")
    p.add_argument("--format", choices=("xanylabeling", "coco", "yolo"), required=True)
    p.add_argument("--classes-file", dest="classes_path", type=Path)
    p.add_argument("--label-source", choices=sorted(ALLOWED_LABEL_SOURCES), default="imported")
    p.add_argument("--review-status", choices=sorted(ALLOWED_REVIEW_STATUSES), default="draft_auto")
    p.add_argument("--source", type=Path, required=True, help="标注目录或 COCO JSON 文件。")
    p.add_argument("--eye-head-expansion", type=float, default=1.15)

    p = command("lint", "检查清单、标注和可选图片，错误退出码为 13。", policy=True)
    p.add_argument("--images-dir", type=Path)
    p.add_argument("--render-qc", dest="render_qc_dir", type=Path, help="默认从清单同级 images 读取图片。")
    p.add_argument("--qc-max-images", type=int, default=16)
    p.add_argument("--allow-unlabeled-positives", dest="require_positive_annotations", action="store_false")
    p.add_argument("--strict-l2-scrubbed", action="store_true")
    p.add_argument("--strict-reviewed", dest="require_reviewed", action="store_true")

    p = command("split-dedup", "按场次切分、去重并计算权重。", out="output_manifest_path", policy=True)
    p.add_argument("--images-dir", type=Path)
    p.add_argument("--embeddings-npz", type=Path)
    p.add_argument("--use-shrinkage-zca", action="store_true")
    lock = p.add_mutually_exclusive_group()
    lock.add_argument("--lock-eval", action="append", help="锁定评测场次，可重复或用逗号分隔。")
    lock.add_argument("--lock-eval-file", type=Path, help="UTF-8 文件，每行一个场次。")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--eval-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-strong-isolation", dest="strong_cross_shoot_isolation", action="store_false")
    p.add_argument("--crowd-cluster-threshold", type=int, default=5,
                   help="达到该匿名集群数的合照不用于跨场次合并，默认 5，设为 0 关闭。")

    p = command("audit", "审计采样配比，默认违规退出 15。", policy=True)
    p.add_argument("--split", dest="split_filter", choices=sorted(ALLOWED_SPLITS | {"all"}), default="train")
    p.add_argument("--neg-repeat", type=float, default=1.0)
    p.add_argument("--style-multiplier", action="append", metavar="STYLE=FACTOR", help="例如 realistic=2.0，可重复。")
    p.add_argument("--report-json", dest="report_json_path", type=Path)
    p.add_argument("--report-md", dest="report_md_path", type=Path)
    p.add_argument("--fail-on-violation", action=argparse.BooleanOptionalAction, default=True,
                   help="默认阻断违规。使用 --no-fail-on-violation 只报告，违规时 ok 仍为 false。")

    p = command("export", "原子导出并生成 SHA-256 文件清单。", out="output_dir")
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--format", dest="export_format", choices=("yolo", "coco"), default="yolo")
    p.add_argument("--class-profile", choices=("full", "head_eye"), default="full")
    p.add_argument("--skip-empty-profile-positives", action="store_true",
                   help="跳过所选类别中没有目标框的正样本。")
    p.add_argument("--strict-l2-scrubbed", action="store_true", help="要求所有导出的 L2 图片已确认脱敏。")
    p.add_argument("--no-copy-images", dest="copy_images", action="store_false")

    p = command("seal-release", "为受控共建成员签发带唯一不可见溯源水印的只读 .tar 快照并登记本地分发台账。",
                out="output_tar_path", policy=True)
    p.add_argument("--images-dir", required=True, type=Path, help="已脱敏图片目录。")
    p.add_argument("--release-id", required=True, help="不可变快照版本号，如 v0.1.0-pilot50。")
    p.add_argument("--recipient", required=True, help="接收者匿名代号或 GitHub 账号，如 fanhuahrg。")
    p.add_argument("--ledger", dest="ledger_path", required=True, type=Path,
                   help="维护者本机私密分发台账（JSONL，严禁上传 Git）。")
    p.add_argument("--secret-key", help="维护者水印密钥（推荐优先使用环境变量而非命令行明文）。")
    p.add_argument("--secret-key-env", default="OFAF_WATERMARK_KEY",
                   help="读取维护者水印密钥的环境变量名，默认 OFAF_WATERMARK_KEY。")
    p.add_argument("--strength", type=float, default=16.0, help="频域水印强度（8–45，默认 16.0）。")
    p.add_argument("--jpeg-quality", type=int, default=92)
    p.add_argument("--nonce", help="可选确定性签发盐值（留空默认使用签发 UTC 时间）。")

    p = command("verify-watermark", "从疑似外泄图片中提取不可见溯源水印并可选匹配本地分发台账。")
    p.add_argument("--image", dest="image_path", required=True, type=Path, help="待检测图片路径。")
    p.add_argument("--ledger", dest="ledger_path", type=Path, help="可选维护者本地私密分发台账（JSONL）。")
    p.add_argument("--secret-key", help="维护者水印密钥（推荐优先使用环境变量）。")
    p.add_argument("--secret-key-env", default="OFAF_WATERMARK_KEY",
                   help="读取维护者水印密钥的环境变量名，默认 OFAF_WATERMARK_KEY。")
    p.add_argument("--min-confidence", type=float, default=0.18, help="判定命中的最低置信度阈值，默认 0.18。")

    p = command("studio", "在本机浏览器标注、打码、体检并打包。启动后请保留完整链接，点击安全退出或按 Ctrl+C 停止服务。", policy=True)
    p.add_argument("--images-dir", type=Path, help="默认读取清单同级的 images 目录。")
    p.add_argument("--model-labels", action="append", metavar="NAME=PATH",
                   help="叠加模型结果，支持清单、质检 JSONL、COCO JSON 或 YOLO 目录。含质检提示最多 8 组，对应按键 2–9。")
    p.add_argument("--qc-hints", type=Path, help="可选的 JSONL 质检提示。")
    gui = command("gui", "在本机浏览器新建脱敏批次或打开已有标注工作台。")
    for sub in (p, gui):
        sub.add_argument("--host", default="127.0.0.1", help="仅允许 127.0.0.1。")
        sub.add_argument("--port", type=int, default=0, help="默认由系统分配空闲端口。")
        sub.add_argument("--open", dest="open_browser", action="store_true", default=False,
                         help="启动后自动打开浏览器。默认仅打印本机链接。")
        sub.add_argument("--no-open", dest="open_browser", action="store_false",
                         help="仅打印本机链接，兼容已有脚本。")
    desk = command("desktop", "以独立原生桌面窗口运行 OpenFurryAF（无浏览器地址栏，关闭窗口自动退出本机服务）。")
    desk.add_argument("--host", default="127.0.0.1", help="仅允许 127.0.0.1。")
    desk.add_argument("--port", type=int, default=0, help="默认由系统分配空闲端口。")
    return parser


def _csv(values):
    return [item.strip() for value in values or [] for item in value.split(",")]


def _locks(values, path):
    if path is None:
        return _csv(values)
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise SchemaValidationError("无法读取评测锁定列表，请检查文件及 UTF-8 编码。") from exc
    shoots = [line.strip() for line in lines if line.strip()]
    if not shoots:
        raise SchemaValidationError("指定的评测锁定列表为空。")
    return shoots


def _multipliers(values):
    result = {}
    for value in values or []:
        tag, _, number = value.partition("=")
        tag = tag.strip()
        if tag in result:
            raise PolicyViolationError("请勿重复指定同一风格的采样倍率。")
        try:
            result[tag] = float(number)
        except ValueError as exc:
            raise PolicyViolationError("风格倍率格式错误，请使用 realistic=2.0 这样的写法。") from exc
    return result


def _run(command, **args):
    # Import numerical backends only for the commands that need them.
    args.pop("json", None)
    if command == "ingest":
        from .ingest import ingest_shoot

        tiers = args.pop("consent") or []
        if len(tiers) > 1:
            raise ConsentError("重复指定了授权级别。", hint="请向用户确认唯一授权级别后再入库。")
        file_list_path = args.pop("file_list_path", None)
        selected_files = None
        if file_list_path is not None:
            try:
                lines = file_list_path.read_text(encoding="utf-8-sig").splitlines()
            except (OSError, UnicodeError) as exc:
                raise SchemaValidationError("无法读取 --file-list 文件，请检查路径与 UTF-8 编码。") from exc
            # Spaces are legal filename characters, including at the start of a name.
            selected_files = [Path(line) for line in lines if line.strip()]
            if not selected_files:
                raise SchemaValidationError("--file-list 为空，没有待入库图片。")
        return ingest_shoot(consent_tier=tiers[0] if tiers else None,
                            scene_tags=_csv(args.pop("scene")), style_tags=_csv(args.pop("style")),
                            selected_files=selected_files, **args)
    if command == "withdraw":
        from .ingest import withdraw_shoot

        return withdraw_shoot(shoot_ids=_csv(args.pop("shoot_id")), **args)
    if command == "import":
        from .importers import import_coco, import_xanylabeling, import_yolo

        source = args.pop("source")
        fmt = args.pop("format")
        if fmt == "yolo":
            return import_yolo(labels_dir=source, **args)
        if args.pop("classes_path") is not None:
            raise SchemaValidationError("--classes-file 仅用于 YOLO。")
        if fmt == "coco":
            return import_coco(coco_json_path=source, **args)
        return import_xanylabeling(labels_dir=source, **args)
    if command == "lint":
        from .linter import lint_manifest

        return lint_manifest(**args)
    if command == "split-dedup":
        from .split_dedup import run_split_dedup

        locks = _locks(args.pop("lock_eval"), args.pop("lock_eval_file"))
        return run_split_dedup(lock_eval_shoots=locks, **args)
    if command == "audit":
        from .auditor import audit_manifest

        return audit_manifest(style_multipliers=_multipliers(args.pop("style_multiplier")), **args)
    if command == "export":
        from .exporter import export_dataset

        return export_dataset(**args)
    if command == "seal-release":
        from .release import resolve_secret_key, seal_release

        key = resolve_secret_key(args.pop("secret_key"), args.pop("secret_key_env"))
        return seal_release(secret_key=key, **args)
    if command == "verify-watermark":
        from .release import resolve_secret_key, verify_watermark_release

        key = resolve_secret_key(args.pop("secret_key"), args.pop("secret_key_env"))
        return verify_watermark_release(secret_key=key, **args)
    raise OfaError("未知子命令。", error_code="INVALID_ARGUMENT")


def _serve(options, machine):
    if options.command == "gui":
        from .launcher_server import LauncherServer

        service = LauncherServer(host=options.host, port=options.port)
        title = "启动器"
    else:
        from .studio_server import StudioServer

        service = StudioServer(options.manifest_path, images_dir=options.images_dir, qc_hints=options.qc_hints,
                               model_labels=options.model_labels, policy_path=options.policy_path,
                               host=options.host, port=options.port)
        title = "工作台"
    with service as server:
        startup = {"ok": True, "url": server.url, "host": server.server_address[0], "port": server.server_port}
        if options.command == "studio":
            startup.update(manifest_path=str(server.manifest_path), images_dir=str(server.images_dir))
        print(canonical_json_dumps(startup) if machine else f"{title}已启动，请打开 {server.url}",
              flush=True)
        try:
            if options.open_browser:
                import webbrowser

                try:
                    webbrowser.open(server.url)
                except (OSError, webbrowser.Error):
                    # The URL is already available even if the browser launcher failed.
                    if not machine:
                        print("无法自动打开浏览器，请手动打开上方链接。", file=sys.stderr)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


def _summary(command, result):
    if "help" in result:
        return result["help"].rstrip()
    if "error_code" in result:
        details = result.get("details", {})
        issues = details.get("violations", [])
        if result.get("errors"):
            first = result["errors"][0]
            issues = [f"第 {first['record']} 条 {first['message']}"]
        return "\n".join([result["message"], *issues, result["hint"]])
    if command == "ingest":
        labels = (f"匹配预标 {result['imported_count']} 张，未匹配正样本 {result['unmatched_label_images']} 张，"
                  f"眼框归属待复核 {len(result['ambiguous_images'])} 张。"
                  if "imported_count" in result else "")
        raw = f"RAW 提取 {result['raw_extracted_count']} 张。" if result.get("raw_extracted_count") else ""
        if result.get("raw_warnings"):
            raw += f"其中 {len(result['raw_warnings'])} 张为黑白预览，请复核。"
        return (f"入库 {result['ingested_count']} 张，拦截 {len(result['rejected'])} 张，"
                f"跳过重复 {len(result['duplicates_skipped'])} 张。{raw}{labels}清单 {result['manifest_path']}")
    if command == "withdraw":
        return f"撤回 {result['removed_count']} 张，剩余 {result['remaining_count']} 张。"
    if command == "import":
        return f"导入 {result['imported_count']} 张图片，共 {result['annotation_count']} 个标注框。"
    if command == "lint":
        return (f"检查 {result['total_records']} 条，0 个错误，{result['warning_count']} 个警告，"
                f"生成 {len(result['qc_rendered'])} 张质检图。")
    excluded = result.get("excluded_rejected_count", 0)
    skipped = f"已排除 {excluded} 张退回图片。" if excluded else ""
    if command == "split-dedup":
        return skipped + f"去重后保留 {result['output_count']} 张，划分结果 {result['split_counts']}。"
    if command == "audit":
        return skipped + f"审计 {result['record_count']} 张，{len(result['violations'])} 项违规，{len(result['warnings'])} 个警告。"
    if command == "seal-release":
        return (
            skipped
            + f"已为 {result['recipient']} 签发受控快照 {result['release_id']}（{result['image_count']} 张，"
            f"指纹 {result['watermark_id']}，平均 PSNR {result['mean_psnr_db']} dB）：{result['output_tar']}"
        )
    if command == "verify-watermark":
        if not result["detected"]:
            return f"未检测到有效溯源水印（crc_ok={result['crc_ok']}，置信度 {result['confidence']}）。"
        hits = result.get("matched_releases") or []
        if hits:
            desc = "，".join(f"{h['recipient']}({h['release_id']})" for h in hits)
            return f"命中溯源水印 {result['watermark_id']}（置信度 {result['confidence']}），匹配签发记录：{desc}。"
        return f"命中溯源水印 {result['watermark_id']}（置信度 {result['confidence']}，未提供或未匹配台账）。"
    if result["skipped_empty_profile_positives"]:
        skipped += f"已跳过 {result['skipped_empty_profile_positives']} 张所选类别无框的正样本。"
    return skipped + f"已将 {result['exported_images']} 条记录导出至 {result['output_dir']}。"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    machine = "--json" in argv
    command = None
    code = 0
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", newline="\n")
    try:
        try:
            options = _parser().parse_args(argv)
            command = options.command
            if command == "desktop":
                from .desktop import launch_desktop

                code = launch_desktop(host=options.host, port=options.port)
                if machine:
                    print(canonical_json_dumps({"ok": code == 0, "desktop_mode": True, "exit_code": code}))
                return code
            if command in ("studio", "gui"):
                return _serve(options, machine)
            result = _run(**vars(options))
            if command == "lint" and not result["ok"]:
                error = SchemaValidationError(f"清单检查发现 {result['error_count']} 个错误。",
                                              hint="请按 errors 中的记录编号和错误原因修正清单。")
                result.update(error.to_dict())
                code = error.exit_code
        except _Help as help_text:
            result = {"ok": True, "help": str(help_text)}
        except OfaError as exc:
            result, code = exc.to_dict(), exc.exit_code
            result.setdefault("hint", "请核对输入文件和参数，使用 --help 查看命令用法。")
        output = canonical_json_dumps(result) if machine else _summary(command, result)
    except Exception as exc:
        code = 1
        error = OfaError(f"执行失败（{type(exc).__name__}）{exc}", exit_code=code,
                         error_code="UNEXPECTED_ERROR", hint="请检查输入、文件权限及磁盘空间。")
        output = canonical_json_dumps(error.to_dict()) if machine else _summary(command, error.to_dict())
    print(output, file=sys.stdout if machine or code == 0 else sys.stderr)
    return code
