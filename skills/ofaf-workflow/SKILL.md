---
name: ofaf-workflow
description: Guide an AI Agent through the OpenFurryAF-Data local intake, privacy scrubbing, Chinese annotation studio launch, geometry linting, and sanitized shoot packaging workflow.
---

# OpenFurryAF-Data Agent 操作技能（`ofaf-workflow`）

当用户希望把本地兽装摄影照片整理成符合 `OpenFurryAF-Data` 规范的脱敏标注场次包时，严格按以下步骤执行。

## Step 1 · 核验必要前提（缺一不可）

在执行任何文件读写前，检查是否已从用户处获得以下 4 项信息；缺失任意一项时，用简洁中文一次性向用户确认：
1. **原始照片目录路径**（绝对路径，只读访问，绝不原地覆盖或删除用户原片）；
2. **授权级别**（必须显式二选一，禁止猜测）：
   - `L1_dual_consent`：新拍双方知情同意，或符合「四不原则」与随时无条件撤回机制的摄影师既有合作创作存量素材；
   - `L2_public_scrubbed`：公开漫展/舞台等场景，核心主体符合 L1 口径（后续须在中文工作台内对背景清晰路人正脸打码，或一键确认无清晰路人）；
   - 若为未授权偷拍/路拍或网络搬运图（`L3`），**直接礼貌拒绝入库**；
3. **主要场景标签**（如 `convention_indoor` / `studio_or_commission` / `outdoor_natural` / `action_motion` 等）；
4. **输出工作目录**（必须位于仓库外部或被 `.gitignore` 严格忽略的本地目录，默认长边上限 `2048px`，可在 `1280–2560px` 间按需调整）。

## Step 2 · 执行脱敏入库（`ofaf ingest`）

调用命令（带 `--json` 便于解析结果）：

```text
ofaf ingest --input <原图目录> --out <本地输出目录> --shoot-id <shoot_xxxxxxxx> --consent <L1_dual_consent|L2_public_scrubbed> --scene <场景标签> --max-edge 2048 --json
```
（若用户提供的是 `.NEF / .ARW / .CR3 / .RAF` 等相机 RAW 目录，追加 `--include-raw` 提取最大内嵌高清预览并按主头转正、去元数据重编码；非命令行用户亦可直接使用 `ofaf gui --open` 或双击根目录 `launch_studio.bat`。）

核对返回 JSON：
- 若存在截断/损坏图片，清晰列出文件名并说明已拦截跳过；
- 确认输出图片均已物理转正、清除全部 EXIF/XMP/IPTC、重命名为匿名文件名；
- 提醒用户在本地私密 `consent_ledger.csv` 中补录本次 `shoot_id` 与授权核验备注（并再次提醒：**绝不上传该台账**）。

## Step 3 · 启动全中文标注与打码工作台（`ofaf studio`）

入库通过后，使用入库结果中的 `manifest_path` 启动服务并保持进程运行。若需对照，可重复传 `--model-labels 名称=路径`。`--qc-hints` 占最后一层，合计最多 8 层。

```text
ofaf studio --manifest <本地输出目录>/raw_manifest.jsonl --json
```

读取启动时打印的 JSON，确认 `ok` 为真后，直接将完整的 `url`（含临时会话令牌）作为本机链接给用户自行点击。默认不自动打开浏览器，不添加 `--open`，也不另行调用浏览器。不要将链接写入共享文档或发给第三方。

需要提示操作时，提供以下速查。

- `·`（数字 1 左侧的反引号键，也支持 `~`）切换全部模型，`1` 切换人工标注，`2–9` 依次切换各模型对照层。采纳模型框会替换当前标注并转为待审，可按 `Ctrl+Z` 撤销。
- `Q / W / E` 分别画全身主体（含头）、兽头、兽眼，`V` 选择（空白处按住左键或任意模式右键可拖动画布），选中眼或头按 `Tab` 切父头或全身主体，`R` 复位视图，`M` 开关路人打码。
- `Enter` 通过并跳下一张，`X` 退回废片，`N` 打开难负例弹窗。弹窗内 `1–9、0` 只选类别，选中会清空当前标注并跳下一张。`?` 查看快捷键。

## Step 4 · 自动体检与打包交付（`ofaf lint` + 打包）

用户通知标注完成后，按以下顺序核对。

1. 对工作台实际保存的清单运行 `ofaf lint --manifest <本地输出目录>/raw_manifest.jsonl --strict-reviewed --render-qc <qc_dir> --json`。
2. 如有报错，列出图片编号和修正原因。L2 未复核默认提示检查，请确认背景无清晰路人正脸（工作台点“确认无清晰路人”）或已局部打码。要求全部 L2 均已完成隐私复核（`scrubbed` 或 `no_bystander`）时加 `--strict-l2-scrubbed`。
3. 体检通过后，使用工作台“打包提交”在清单同级生成本地 `.tar` 场次包。核对回执中的路径、记录数和 SHA-256。包内含 `images/`、`labeled_manifest.jsonl`、`SHA256SUMS`，排除已退回图片，不自动上传。
