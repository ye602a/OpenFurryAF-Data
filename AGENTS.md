# AGENTS.md · OpenFurryAF-Data AI Agent 协作契约

> 本文件面向所有接入本仓库的 AI Agent（Antigravity / Claude Code / Codex / Cursor / Orca 等）。当你帮用户整理、脱敏、标注或校验兽装 AF 数据时，请严格遵守以下规则。

## 1. 绝对红线（任何情况下禁止违反）

1. **绝不猜测授权级别**：调用入库脱敏命令前，必须得到用户明确口头确认授权级别是 `L1_dual_consent`（新拍双方知情同意，或符合四不原则与随时可撤回机制的摄影师既有合作创作存量）还是 `L2_public_scrubbed`（公开漫展/舞台等场景，核心主体符合 L1 口径且背景清晰路人须在工作台复核或打码）。用户未说明时，**必须停下来追问，严禁自动填默认值**。拒绝处理未授权偷拍/路拍与搬运网图（`L3`）。
2. **绝不把真实图片或私密台账提交到 Git**：原始图片、脱敏图片、`*consent_ledger*.csv` 与任何包含毛主 CN 的本地文件严禁 `git add` 或上传公开仓库。
3. **绝不将本仓库用于生成式 AI 或实名身份库**：严禁在清单、文件名或元数据中写入毛主真实 CN / 社交账号 / 本地个人目录名。
4. **工程安全门禁**：开发或测试本仓库脚本时，严禁使用裸 `assert` 作为输入校验（全部命令须在 `python -O` 下保持完全一致的拒绝与报错行为）。

## 2. 标准 AI Agent 引导流程（用户只给“照片目录”时）

当用户说“帮我按 OpenFurryAF-Data 流程处理某个文件夹里的照片”时，按以下 4 步执行（详见 [skills/ofaf-workflow/SKILL.md](skills/ofaf-workflow/SKILL.md)）：

1. **前置确认（仅问缺失项）**：确认照片目录路径、授权级别（`L1` 还是 `L2`）、默认场景标签（如漫展室内 / 约拍 / 运动）、是否已有预标（`YOLO / COCO / X-AnyLabeling`），以及是否需要自定义长边上限（默认 `2048px`，允许 `1280–2560px`）。
2. **自动入库与脱敏**：运行 `ofaf ingest --json ...` 完成坏图拦截、EXIF 物理转正、元数据全清、训练级缩放、匿名重命名（已有预标时附加 `--with-labels` 与 `--label-format`，原始像素坐标另加 `--labels-oriented-as raw`），并引导记录本地私密 `consent_ledger.csv`。
3. **拉起中文人类标注工作台**：运行 `ofaf studio --manifest ... --json`（如需对照可重复传 `--model-labels 名称=路径`）在本机回环地址启动全中文浏览器工作台，直接把完整链接发给用户打开（默认不自动弹浏览器）。用户直接在网页内完成 L2 路人打码/复核、`Body/Head/Eye` 标框、审核与 10 大类难负例一键分类。
4. **人类标完后的自动体检与打包**：用户告知标注完成后，运行 `ofaf lint --manifest <清单路径> --strict-reviewed --strict-l2-scrubbed --json` 检查待审预标、L2 隐私、几何归属、残头、≤2 眼与负样本零框规则。通过后在工作台打包，提交前核对手工未审核图片数。

## 3. 仓库速查地图

- 规范文档：[docs/00_charter_and_roles.md](docs/00_charter_and_roles.md) ~ [docs/05_storage_and_training_governance.md](docs/05_storage_and_training_governance.md)
- 数据契约：[schemas/manifest_record.schema.json](schemas/manifest_record.schema.json) · [schemas/bucket_policy.example.json](schemas/bucket_policy.example.json)
- 工具箱规格：[tools/README.md](tools/README.md)
- 红队测试规范：[tests/README.md](tests/README.md)
