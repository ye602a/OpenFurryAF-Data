# OpenFurryAF-Data 命令行工具与本地工作台

安装项目后使用 `ofaf`。也可以在源码根目录设置 `$env:PYTHONPATH='src'`，用 `python -O -m openfurryaf_data` 代替 `ofaf`。运行 `ofaf <子命令> --help` 查看完整参数。[快速开始](../README.md#快速开始)给出了从入库到体检的示例。

所有子命令都接受 `--json`，可放在子命令前或后。标准输出为一个 UTF-8 JSON 对象。失败时检查退出码和 `error_code`、`message`、`hint`。工作台在启动时就输出链接，服务会持续运行到安全退出或按 `Ctrl+C`。

## 十二个子命令

除 `desktop`、`ingest`、`gui` 与 `verify-watermark` 外，所有命令都需要 `--manifest <清单路径>`。下表中的输出文件或目录用 `--out` 指定。

| 子命令 | 主要参数和行为 | 输出 |
| --- | --- | --- |
| `desktop` | 以独立原生桌面窗口运行完整启动台与标注工作台（需安装可选依赖 `pip install ".[desktop]"`，或用 `python scripts/build_desktop_exe.py` 打包为单文件 `OpenFurryAF.exe`）；无浏览器地址栏、原生系统目录选择框、单窗口无缝切换「`← 返回批次`」与安全关闭保护 | 原生桌面窗口；关闭窗口时自动保存提示并安全退出全部本机服务 |
| `gui` | 启动本机浏览器图形启动台（根目录亦可双击 `launch_studio.bat`），支持原生弹窗选目录、万级原片**原地预览选片**（不搬不复制原片、本机缩略图缓存、文件夹树与键盘 `P/U/X/Space` 筛片）、自动建独立子目录 `batch_<场次号>`、多线程并行脱敏与实时进度取消 | 本机启动台链接，并托管打开对应的 `studio` 会话 |
| `ingest` | `--input` 原片目录、`--shoot-id` 匿名场次号、`--consent` 授权、`--scene` 场景；可选 `--include-raw` 定点提取 NEF/ARW/CR3/RAF 等最大内嵌高清图（`--raw-min-long-edge` 默认 1280px）、`--workers` 多线程并行（1–32，默认自动取 CPU 核数上限 8）与 `--file-list` 仅导出已选清单 | 独立目录，含 `images/`、`raw_manifest.jsonl`、`SHA256SUMS`（尚未生成 `.tar`，需审核后在工作台打包） |
| `withdraw` | `--shoot-id` 可重复或用逗号分隔。受控图片副本仍需另行核销 | 剔除指定场次后的 JSONL 文件 |
| `import` | `--source` 指定已入库图片对应的标注，`--format` 选 `yolo`、`coco` 或 `xanylabeling`。眼框归属不明时报错 | 新 JSONL 文件 |
| `studio` | 本机浏览器内编辑、审核、打码和打包。默认读取清单同级的 `images/`，可用 `--images-dir` 指定 | 启动链接。保存时更新传入的清单，应用打码时更新脱敏副本 |
| `lint` | 检查字段、框坐标、父子归属、每头最多两眼、负样本零框。传 `--images-dir` 检查图片，`--render-qc <目录>` 生成抽样图并默认读取同级 `images/` | 检查结果，错误退出码 13 |
| `split-dedup` | 按 SHA-256 去重、按场次与匿名集群隔离切分、降低高频集群权重。`--lock-eval` 或 `--lock-eval-file` 锁定评测场次 | 带切分和权重的 JSONL 文件 |
| `audit` | 比较原始占比和加权采样后占比，默认检查训练集。`--split all` 检查全清单，`--policy` 指定配比策略 | 可用 `--report-json`、`--report-md` 输出报告，违规默认返回 15 |
| `export` | 要求 `--images-dir`。用 `--format yolo` 或 `--format coco` 选择格式，`--class-profile full` 或 `head_eye` 选择类别 | 含 `release_manifest.sha256` 的发布目录，重复导出会替换该目录，请勿混放其他文件 |
| `seal-release` | 维护者签发 Tier 2 受控快照：强制通过已审核与 L2 隐私门禁、自动排除 `rejected`，用 `OFAF_WATERMARK_KEY` 为所有图片嵌入抗重压缩/缩放的 64 位不可见频域溯源指纹并登记私密 `--ledger` | 原子写入只读 `.tar`（含 `images/`、`labeled_manifest.jsonl`、`RELEASE_NOTICE.txt`、`SEAL_METADATA.json`、`SHA256SUMS`） |
| `verify-watermark` | 传入 `--image <疑似图片>` 与维护者密钥（环境变量 `OFAF_WATERMARK_KEY`），提取 64 位溯源指纹并校验 CRC-16；附加 `--ledger` 可直接定位签发版本与接收者 | 检测结果 JSON（`detected`、`watermark_id`、`confidence`、`matched_releases`） |

入库前须明确确认 `L1_dual_consent` 或 `L2_public_scrubbed`。缺失、重复或无效授权返回 10。每场单独输出，长边默认 2048 像素，允许 1280–2560，不放大原图。默认跳过损坏图片，`--strict-corrupt` 可要求整批中止。还没标注的正样本可先用 `lint --allow-unlabeled-positives` 检查。

## 预标和对照层

- **原片已有标注**时，在 `ingest` 命令追加 `--with-labels <路径> --label-format yolo|coco|xanylabeling`。YOLO 和 X-AnyLabeling 使用目录，COCO 使用 JSON 文件。默认标注已按 EXIF 转正，原始像素坐标要加 `--labels-oriented-as raw`。可用 `--strict-ambiguous` 让眼框归属不明时中止，默认记录待复核项。模型预标可加 `--label-source auto_model`。
- **已入库且需要写入标注**时，用 `import` 生成新清单，再指定该清单启动工作台。两种导入方式都支持用 `--classes-file` 指定 YOLO 类别表。
- **仅作对照**时，在 `studio` 命令重复传 `--model-labels 名称=路径`，支持标注清单 JSONL、质检提示 JSONL、COCO JSON 或 YOLO 目录。使用与脱敏图片匹配的结果，模型名称不能重复，路径不能包含 `..` 或指向符号链接。YOLO 文件按图片编号或文件名主干匹配。可另传 `--qc-hints <提示.jsonl>`，它占最后一个对照层，合计最多 8 层。

```powershell
ofaf studio --manifest raw_manifest.jsonl --model-labels "模型A=predictions.jsonl" --model-labels "模型B=labels" --qc-hints qc.jsonl --json
```

**采纳对照框**时，工作台会保留 COCO 和标注清单 JSONL 中通过校验的父子关系、角色编号及遮挡、微糊等属性。父框与分组冲突时仍可查看对照层，但不能用它替换本图标注。

YOLO 等无分组结果中，如果一只眼同时落在多个头框的候选范围内，采纳和「整理父子归属」都会让它保持未关联。请选中眼框，按 `Tab` 切换到正确的父头，再按 `Enter` 审核。可用 `Ctrl+Z` 撤销采纳。

## 工作台快捷键与保存

服务只绑定 `127.0.0.1`，默认自动分配端口。**默认只打印完整链接，不自动打开浏览器**。文本模式直接点击链接，JSON 模式读取 `url`。仅在明确需要自动打开时加 `--open`，`--no-open` 保留兼容。链接含临时会话令牌，请只在本机使用。

| 按键 | 操作 |
| --- | --- |
| `·` / `~` | 按数字 1 左侧的反引号键，切换全部模型显隐，保持人工标注的显示状态 |
| `1` | 切换人工标注，包括当前编辑框与归属连线 |
| `2–9` | 按传入顺序切换各对照层。上例中 `2` 控制模型 A，`3` 控制模型 B，`4` 控制质检提示 |
| `Q / W / E`、`V` | 画全身主体（含头）、兽头、兽眼，或选择、移动和缩放标注框。画布点击与绘制严格子框优先（兽眼 > 兽头 > 全身），先画眼也能补头关联 |
| `Tab` / 图层拖拽 | 选中兽眼切换父头，选中兽头切全身主体或设为独立兽头；也可在右侧「本图标注」像 PS 图层一样直接拖动兽头/兽眼挂载到目标父图层或拖到底部解除归属 |
| `T / O / B / S` | 可选特殊画面特征标记（正常图不用点）：贴边残头/截断、局部遮挡、运动微糊、远景极小 |
| `M` | 开关路人打码。退出工具会清空未应用的区域。应用后仅更新脱敏副本，服务退出前可单独撤销上次打码 |
| `N` | 打开难负例弹窗。此时 `1–9、0` 只选类别，选中后清空本图标注框、保存并跳到下一张。`Esc` 取消 |
| `Enter`、`X` | 通过并跳到下一张，或退回废片并跳到下一张 |
| `Ctrl+S`、`Ctrl+Z` | 保存本图、撤销标注或隐私确认。采纳模型框会替换本图标注并转为待审，可撤销 |
| `R`、`G`、`?` | 复位视图、切换已脱敏缩略图网格总览（`Esc` 返回单图）、查看完整快捷键。滚轮缩放 50% 至 1000%，空格拖动或中键平移 |

## 审核、打包与合池

- 导入预标默认进入 `draft_auto`，带标入库时未匹配到预标的正样本也会进入待审。用 `lint --strict-reviewed` 检查待审项。点击“打包提交”在清单同级生成本地 `.tar` 包，含 `images/`、`labeled_manifest.jsonl` 和 `SHA256SUMS`，不会上传。默认打包、切分、审计和导出会排除 `rejected`，返回 `excluded_rejected_count`，并阻断剩余的 `draft_auto`。
- 工作台打包成功后会提示未审核图片数量。打包接口传 `require_approved: true` 可要求包内图片全部审核通过。
- L2 图片须人工检查清晰路人正脸。无需打码时点“确认无清晰路人”（`privacy_status=no_bystander`），再点撤回（`unchecked`）。应用打码后为 `scrubbed`，撤销打码会恢复原复核状态。`lint` 和 `export` 可用 `--strict-l2-scrubbed`，打包接口可传 `strict_l2_scrubbed: true` 要求所有 L2 记录完成隐私复核。
- `split-dedup` 可用 `--images-dir` 提取轻量指纹，或用 `--embeddings-npz` 读取外部特征。两者都省略时沿用已有集群，若无集群则仅按场次和精确哈希处理。评测锁定文件采用 UTF-8，每行一个场次。默认 `--crowd-cluster-threshold 5`，含至少 5 个匿名集群的合照不参与跨场次合并，仍按场次切分并报告合照集群重叠。设为 `0` 恢复全部集群隔离。
- `export --class-profile head_eye` 遇到仅标 Body 的正样本默认报错。YOLO 和 COCO 都可加 `--skip-empty-profile-positives` 跳过这些图片，保留难负例。
- `audit` 默认在违规时先写指定报告再返回 15。仅观察时可用 `--no-fail-on-violation`，此时违规仍返回 `ok: false`，进程退出码为 0。
