# OpenFurryAF-Data

<p align="center">
  <img src="docs/assets/openfurryaf_hero_banner.png" alt="OpenFurryAF-Data Hero Banner" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ye602a/OpenFurryAF-Data/actions/workflows/ci.yml"><img src="https://github.com/ye602a/OpenFurryAF-Data/actions/workflows/ci.yml/badge.svg" alt="CI Status"></a>
</p>

**跨品牌兽装自动对焦（AF）开放数据规范、AI Agent 友好脱敏标注流程与净室数据基建。**

> **给毛主与兽圈朋友先说一句大白话**：这不是“拿兽装照片喂 AI 画图 / 炼丹”！我们做的是像手机“人脸绿框”、相机原厂“动物眼控对焦”一样的**纯找眼睛坐标技术**——**不画图、不学画风、不认圈名、公开 GitHub 永远 0 张真实原图、毛主随时可撤回**。👉 [60 秒大白话 Q&A（欢迎直接转发给毛主）](docs/FAQ_for_fursuiters.md)

<p align="center">
  <img src="docs/assets/openfurryaf_for_fursuiters_card.png" alt="给毛主与兽圈朋友：相机眼控对焦 ≠ AI 绘画炼丹" width="100%">
</p>

`OpenFurryAF-Data` 是一个**平台无关、100% 净室、非生成式**的上游社区数据基础设施项目。采用**「公开规范工具 + 受控私有图片池 + 本机私密授权台账」三层隔离架构**，让兽装摄影师、产品设计师与各品牌相机开发者能够在保护毛主隐私与核心标注资产的前提下高效协作。

---

## 核心特色与边界

| 我们提供什么（公开层） | 我们坚决不做什么（红线切割） |
| :--- | :--- |
| 统一的 `Body(含头) / Head / Eye` 标注规范与 10 大类困难负样本 SOP | **绝不把真实照片上传公开 GitHub**（真实图片仅在 Tier 2 受控池流转） |
| **AI Agent 友好工作流**：向 Agent 提供照片路径并确认授权后，自动脱敏并拉起全中文标注工作台 | **绝不用于**任何生成式 AI（不生图、不修图、不学画风、不还原图像） |
| 面向兽装痛点深度优化的独立桌面应用（`OpenFurryAF.exe` / `ofaf desktop`）与离线中文标注工作台（`ofaf studio`） | **绝不做**毛主 CN 名称识别 / 实名身份检索库，仅用不可反查匿名集群 ID |
| 100% 净室入库脱敏、场次防泄漏、匿名降权、有效桶配比审计与 YOLO/COCO 导出 | **不涉及**任何单一品牌的机内固件逆向、NPU 编译、模型烧录或联调 |

---

## 三层隔离与端到端流水线全景

<p align="center">
  <img src="docs/assets/openfurryaf_3tier_pipeline.png" alt="OpenFurryAF-Data 3-Tier Architecture & Pipeline" width="100%">
</p>

## 如何贡献、共享与获取兽装标注数据

所有合作素材须符合合作创作/知情授权口径与「四不原则」（严格拒收未授权偷拍与网图，毛主随时可无条件撤回），原片与授权台账只留在摄影师本地；通过仓库工具（或 AI Agent 一句话引导）在本机完成清 EXIF、匿名重命名并生成长边默认不超过 `2048px` 的训练图，再经全中文 `ofaf studio` 标框或极速审核（已有 `YOLO / COCO / X-AnyLabeling` 标注也支持一键同步导入）后提交合池。公开 GitHub 永远不放真实原图，审核通过的脱敏数据仅以只读受控快照包在共建池内共享（严禁外传或用于生成式 AI，毛主随时可凭匿名场次号撤回）；获取方式按需灵活选择——不想折腾训练的可由维护者托管按标准开源架构出权重（如 ONNX），深度参与共建且需针对索尼/佳能/富士等平台定制的开发者可按承诺领取受控快照自训，也可直接用公开工具链独立处理和训练自己的合规素材。

> [!TIP]
> **想一起参与或共享标注数据？放心大胆直接来找我就行！**
>
> 不管你是手里有合规兽装照片想贡献的摄影师、愿意帮忙标框复核的朋友，还是想一起把兽装对焦做到更多品牌相机上的开发者——**完全不用先啃完所有文档，也不用担心不会用工具**。直接加入 QQ 共建群 **`1138899741`**，进群直接找**群主**说明来意就行，授权口径、工具怎么用、数据怎么共享，都会由我亲自跟你说明、带你上手；不方便加 QQ 的朋友也可以直接在本仓库提 [Issue](https://github.com/ye602a/OpenFurryAF-Data/issues) 联系我（规则细则可按需参阅 [三层存储与分级训练治理](docs/05_storage_and_training_governance.md)）。

---

## 仓库目录导航

```text
OpenFurryAF-Data/
├── LICENSE
├── ROADMAP.md                         # 项目当前进度、已完成清单与待推进事项
├── AGENTS.md                          # AI Agent 协作契约与红线护栏
├── skills/
│   └── ofaf-workflow/SKILL.md         # AI Agent 一键引导“脱敏 → 中文标注 → 质检打包”技能
├── docs/
│   ├── FAQ_for_fursuiters.md          # 给毛主与兽圈朋友的 60 秒大白话说明（相机对焦 ≠ 画图 AI）
│   ├── 00_charter_and_roles.md        # 共建章程、四条红线与异步角色分工
│   ├── 01_annotation_sop.md           # Body/Head/Eye 标注规范与 10 大类困难负样本 SOP
│   ├── 02_consent_and_privacy.md      # 兽装素材授权明白纸、三级准入与脱敏规范
│   ├── 03_eval_and_ratio_protocol.md  # 统一评测口径（PhotoW / Zero-FP）与配比审计规范
│   ├── 04_pilot_playbook.md           # 380 张漫展/运动首期小批量试点执行手册
│   └── 05_storage_and_training_governance.md  # 三层存储、分级训练治理与私有辅助接口说明
├── schemas/
│   ├── manifest_record.schema.json    # 标准化 JSONL 单行记录 JSON Schema
│   ├── bucket_policy.example.json     # 样本配比与风控门禁配置模板
│   └── consent_ledger.template.csv    # 贡献者本地留存的授权台账模板（永不上传）
├── examples/
│   ├── sample_manifest.jsonl          # 100% 合成虚拟示例数据清单
│   └── build_synthetic_demo.py        # 30 秒生成 6 张零真图纯合成体验包（含模型对照层）
├── src/openfurryaf_data/              # CLI、数据处理模块、本地服务、原生桌面端与内嵌工作台
├── scripts/                           # Windows 独立可执行程序 OpenFurryAF.exe 一键打包脚本
├── tools/                             # 净室 CLI 工具箱与 ofaf studio 中文工作台使用说明
└── tests/                             # 自动化与 python -O 红队门禁单测
```

---

## 快速阅读入口

- **查看最新进度与待办**：[ROADMAP.md](ROADMAP.md)
- **普通毛主 / 兽圈朋友快速澄清误解**：[给毛主与兽圈朋友的 60 秒大白话说明](docs/FAQ_for_fursuiters.md)
- **首次了解 / 评估是否加入共建**：[共建章程与分工](docs/00_charter_and_roles.md) · [三层存储与分级训练治理](docs/05_storage_and_training_governance.md)
- **发给毛主确认授权**：[授权明白纸与隐私脱敏约定](docs/02_consent_and_privacy.md)
- **AI Agent 一键带跑流程**：[AGENTS.md](AGENTS.md) · [skills/ofaf-workflow/SKILL.md](skills/ofaf-workflow/SKILL.md)
- **参与选图与标注复核**：[标注规范与 10 大类困难负样本 SOP](docs/01_annotation_sop.md) · [380 张试点手册](docs/04_pilot_playbook.md)
- **各品牌相机开发者消费数据**：[manifest_record.schema.json](schemas/manifest_record.schema.json) · [统一评测与配比规范](docs/03_eval_and_ratio_protocol.md)

---

## 快速开始

需要 Python 3.10+、Pillow 10+ 和 NumPy 1.24+（跨平台支持 Windows / macOS / Linux，已通过 Ubuntu + Windows 双平台 CI 验证）。示例假设素材已满足 `L1` 合作创作/知情授权口径（详见[授权明白纸](docs/02_consent_and_privacy.md)），原片和输出都在仓库外；请按实际授权和场景填写参数，每场使用独立的匿名场次号与输出目录。

### 方式零：30 秒零真图快速体验（无需准备照片，直接体验工作台与多模型对照）

```bash
pip install .
python examples/build_synthetic_demo.py --out ../ofaf_synthetic_demo
ofaf studio --manifest ../ofaf_synthetic_demo/raw_manifest.jsonl --model-labels "DemoModel=../ofaf_synthetic_demo/demo_model_overlay.jsonl"
```

### 方式一：独立桌面版 `OpenFurryAF.exe`（强烈推荐给摄影师 / 标注员）

面向非命令行用户提供**原生暗色桌面软件**——**无黑框命令行、无浏览器网址栏、关闭窗口自动退出本机服务**：

- **直接下载使用（Windows）**：前往本仓库 [Releases](https://github.com/ye602a/OpenFurryAF-Data/releases) 下载 `OpenFurryAF.exe` 双击即用（依赖 Windows 10/11 自带 WebView2 运行时；未签名可执行文件首次打开如遇 SmartScreen 提示，点「更多信息 → 仍要运行」即可）。
- **从源码运行或自构建 `.exe`**：

```bash
pip install ".[desktop]"
ofaf desktop
# 如需在本地自行打包单文件 dist/OpenFurryAF.exe（需额外安装 pyinstaller）：
python scripts/build_desktop_exe.py --clean
```

内置**万级原片原地预览选片**（不搬不复制原片、本机缩略图缓存、`P/U/X/Space` 键盘快筛）、**多线程高速 RAW 内嵌图提取**（`≥1280px` 硬门禁 + 自动转正去元数据）、**自动建批次子目录**、**聚光新手引导**、单窗口无缝切换标注工作台与「`← 返回批次`」，顶部「设置」支持在 `兽装 Furry` 与 `Kiger` 预设间切换。

### 方式二：本地浏览器启动台（跨平台 macOS / Linux / Windows）

```bash
pip install .
ofaf gui --open
```

（Windows 源码用户也可继续双击 `launch_studio.bat` 启动本机浏览器版；如需手动复制链接而不自动弹浏览器，省略 `--open` 即可。）

### 方式三：命令行 `ofaf`（推荐给开发者 / AI Agent）

```bash
pip install .
ofaf ingest --input ../photos --out ../shoot_demo01 --shoot-id shoot_demo01 --consent L1_dual_consent --scene convention_indoor --json
ofaf studio --manifest ../shoot_demo01/raw_manifest.jsonl
```
（若目录内含 `.NEF/.ARW/.CR3/.RAF` 等 RAW 文件，可在 `ofaf ingest` 追加 `--include-raw`。）

<details>
<summary>免安装直接运行（PowerShell 备选）</summary>

```powershell
$env:PYTHONPATH='src'
python -O -m openfurryaf_data ingest --input ../photos --out ../shoot_demo01 --shoot-id shoot_demo01 --consent L1_dual_consent --scene convention_indoor --json
python -O -m openfurryaf_data studio --manifest ../shoot_demo01/raw_manifest.jsonl
```

</details>

工作台默认只打印本机链接。保留终端，点击完整链接进入标注页。需要自动打开时才加 `--open`，原有 `--no-open` 仍有效。已有预标可在入库时传 `--with-labels` 和 `--label-format`。只想对照时，启动工作台时重复传 `--model-labels 名称=路径`，详见[工具用法](tools/README.md)。

- 按 **`·`**（`1` 左侧的反引号键，也支持 `~`）切换全部模型，**`1`** 切换人工标注，**`2–9`** 逐个切换最多 8 个对照层，含可选的质检提示。
- `Q / W / E` 画全身、兽头、兽眼，`V` 选择，选中眼或头按 `Tab` 切换父头或全身主体。`M` 给路人打码，L2 无需打码时点“确认无清晰路人”。`R` 复位视图。`N` 打开难负例弹窗，弹窗内 `1–9、0` 用于选类。
- `Enter` 通过并跳到下一张，`X` 退回废片，`G` 切换脱敏缩略图网格总览，`?` 查看帮助。完成后点击“打包提交”生成本地场次包，再安全退出。也可以在保存后单独体检。

```bash
ofaf lint --manifest ../shoot_demo01/raw_manifest.jsonl --images-dir ../shoot_demo01/images --strict-reviewed --json
```

## 推进节奏

- **Step A（已完成）**：仓库骨架、7 份核心规范/治理与毛主说明文档、JSON Schema、AI Agent 技能契约定稿。
- **Step B（已完成）**：100% 净室 `ofaf` CLI 核心内核（`ingest / withdraw / import / lint / split-dedup / audit / export` + 外部 Provider SPI）与 `python -O` 全量红队单测。
- **Step C（已完成）**：[本地浏览器工作台 `ofaf studio`](tools/README.md) 支持多模型对照、快速审核、按需打码和本地打包。
- **Step D（已上线 GitHub，准备试点）**：公开规范、工具与文档已上线 GitHub，接下来与首批摄影师和相机开发者按[试点手册](docs/04_pilot_playbook.md)先用 50 张探路，再开展 380 张漫展与运动照片试点。照片和私密台账永不随仓库发布。

---

## 下游消费与跨品牌生态（独立维护）

`OpenFurryAF-Data` 本身**严格保持品牌与硬件中立**；各品牌相机开发者与独立项目可单向消费本规范与工具链，并各自独立维护模型架构、色域适配与固件/运行时逻辑：

| 生态方向 | 独立项目 / 状态 | 与本上游的关系 |
| :--- | :--- | :--- |
| **Nikon EXPEED 7 机内对焦** | [FurryKON](https://github.com/ye602a/FurryKON)（独立仓，已实机验证） | 下游参考消费方之一；后续 `V3.5 / V4 / V5` 数据配比迭代拟单向采用本上游规范与合规脱敏池 |
| **Sony / Canon / Fujifilm 等其他品牌** | 开放共建中 | 欢迎各品牌独立适配项目使用标准 `YOLO / COCO` 导出格式并提 PR 登记 |
| **跨平台轻量预标注工具** | Phase 2 规划中 | 拟基于纯洁净人工复核框与 Apache-2.0 / MIT 标准架构构建，服务全社区标注提速 |
