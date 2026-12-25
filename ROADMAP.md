# OpenFurryAF-Data 项目进度与路线图

> **更新日期**：2026-12-25 · **当前基线**：已发布 **`v0.3.0`**（`https://github.com/ye602a/OpenFurryAF-Data/releases/tag/v0.3.0`），提供 **Windows 独立原生桌面版 `OpenFurryAF.exe` / `ofaf desktop`**（无黑框/无浏览器地址栏/原生目录选择器/单窗口切换）、万级原片原地选片、多线程定点 RAW 脱敏、游戏式聚光新手引导、工作台右侧栏重构与**新版 8 场景统一标注图解 SOP**，Ubuntu + Windows 双平台 CI 全绿，正在推进 **50 张探路包人工复核 → 380 张首期试点（Phase 1）**。

---

## 一、已完成清单（已验证并推送至 `main`）

### 1. 规范、伦理与治理文档（7 份）
- [x] [docs/FAQ_for_fursuiters.md](docs/FAQ_for_fursuiters.md)：给毛主与兽圈朋友的 60 秒大白话说明（直面“是否喂 AI 画图 / 认圈名 / 撤回权”质疑）
- [x] [docs/00_charter_and_roles.md](docs/00_charter_and_roles.md)：共建章程、四条红线与四类角色异步分工
- [x] [docs/01_annotation_sop.md](docs/01_annotation_sop.md)：跨品牌 `Body(含头/含半装) / Head(脸壳去高耳与Kig长假发) / Eye(全尺度统一可见眼片，瞳孔点人工不强制)` 8 场景图解规范与 10 大类困难负样本 SOP
- [x] [docs/02_consent_and_privacy.md](docs/02_consent_and_privacy.md)：毛主与摄影师授权明白纸（明确合作创作存量路径 + 四不原则 + 随时无条件撤回）、L1/L2/L3 准入红线与 `2048px` 训练级脱敏约定
- [x] [docs/03_eval_and_ratio_protocol.md](docs/03_eval_and_ratio_protocol.md)：统一评测口径（`PhotoW` / `Zero-FP` / 双边门禁）与双口径桶配比审计规范
- [x] [docs/04_pilot_playbook.md](docs/04_pilot_playbook.md)：380 张漫展/运动首期试点执行手册
- [x] [docs/05_storage_and_training_governance.md](docs/05_storage_and_training_governance.md)：三层存储隔离、分级训练治理与外部辅助插件 SPI 口径

### 2. 数据契约与 AI Agent 友好协议
- [x] [schemas/manifest_record.schema.json](schemas/manifest_record.schema.json)：标准化 JSONL 记录 Schema（含 `review_status`、`label_source`、`privacy_scrubbed`、`privacy_status`、`max_edge_px`、`identity_cluster_ids` 匿名正则）
- [x] [schemas/bucket_policy.example.json](schemas/bucket_policy.example.json)：黄金配比与风控门禁配置模板
- [x] [schemas/consent_ledger.template.csv](schemas/consent_ledger.template.csv)：摄影师本机私密授权台账模板（被 `.gitignore` 严格隔离）
- [x] [AGENTS.md](AGENTS.md) & [skills/ofaf-workflow/SKILL.md](skills/ofaf-workflow/SKILL.md)：AI Agent 协作契约与一键引导技能

### 3. 100% 净室 CLI 工具箱（`openfurryaf_data` / `ofaf`）
- [x] `ingest` / `withdraw`：坏图拦截、EXIF 物理转正、元数据全清、`2048px`（可配置 `1280–2560px`）等比缩放、强制 `L1/L2` 授权门禁、`--include-raw` 提取 NEF/ARW/CR3/RAF 等最大内嵌高清预览（`≥1280px` 硬门禁 + 主头转正）、`--with-labels` 同步带标转正入库（YOLO/COCO/X-AnyLabeling）与按场次撤回
- [x] `desktop` / `OpenFurryAF.exe`：基于 `pywebview`（Windows WebView2）与 `PyInstaller` 的独立单文件桌面应用，无命令行黑框与浏览器地址栏、支持原生目录选择框、单窗口无缝切换启动台与工作台及关闭前草稿保存保护（附 `scripts/build_desktop_exe.py` 与 Release 自动构建流）
- [x] `gui` / `launch_studio.bat`：本机图形启动台，支持原生弹窗选目录、万级原片原地预览选片（`P/U/X/Space` 键盘筛片 + 隔离本机缩略图缓存）、自动建 `batch_<场次号>` 子目录、多线程并行脱敏进度与取消、自动识别 RAW 并挂载 1–8 组外部模型对照进入工作台，顶部「设置」支持 `兽装 Furry / Kiger` 预设切换
- [x] `import`：兼容导入 `YOLO / COCO / X-AnyLabeling`，眼框归属不明时中止并交人工复核
- [x] `lint`：全量 Schema/几何/`≤2` 眼/`1.15×` 父头/负样本零框/全身漏头非阻断提醒/`--render-qc` 抽样渲染
- [x] `split-dedup`：精确去重、轻量视觉指纹与外部向量 SPI、可选收缩白化去偏、`union-find` 跨场次防泄漏、`--lock-eval` 评测集锁定与高频角色平滑降权
- [x] `audit`：原始占比 vs 加权采样有效占比双口径审计（JSON/Markdown 报表，越界硬退出码 `15`）
- [x] `export`：原子暂存提交导出 `YOLO`（`full` / `head_eye` + 权重表）与 `COCO`，生成确定性 `release_manifest.sha256`
- [x] `seal-release` / `verify-watermark`：Tier 2 受控快照原子签发与按接收者嵌入 64 位抗重压缩/缩放频域盲水印（纯 Pillow + NumPy 零新依赖），支持维护者私密 `release_ledger.jsonl` 溯源核验
- [x] `examples/build_synthetic_demo.py`：30 秒生成 6 张零真图纯合成体验包（含多人/L2/残头/难负例/对照模型层），方便外部开发者无门槛试用工具链

### 4. 全中文离线标注与审核工作台（`ofaf studio`）
- [x] 零外链 CDN、零 `innerHTML`、Obsidian 暗房界面与单行自适应折射液态玻璃 HUD
- [x] 双向自动父子归属 + 拖动保护 + `Head → Body` `Tab` 切归属与脱离 +「整理父子归属」按钮、`全身主体（含头）` 提醒、L2 三态隐私复核与局部打码（`M` / `Esc`）、大圆角风格/场景卡片、`N` 键 10 类难负例选卡
- [x] Windows 中文输入法物理键位兜底、`V` 选择模式左键/右键拖动画布、画框/拖动防误触死区、最大 1000% 缩放
- [x] 多模型对照与极速审核：`·` 显隐全部模型、`1` 人工标注、`2–9` 多模型叠层（最多 8 组）+ 一键采纳与 `Ctrl+Z` 恢复、`Enter` 通过下一张 / `X` 退回废片
- [x] 本地 `127.0.0.1` 会话令牌 + `Host/Origin` 校验 + 严格 CSP + Windows 提前拒绝排空修复；默认仅打印链接不擅自弹浏览器

### 5. 视觉资产、边界加固与自动化门禁
- [x] 6 张项目视觉图（Hero Banner、给毛主一图看懂卡片、三层隔离流水线、旧版四大黄金法则图例、新版 **8 场景统一标注图解基础篇 + 进阶篇**，全部 100% 合成示意零真图且 `EXIF = 0`）
- [x] GitHub Actions 双平台 CI（`.github/workflows/ci.yml`）：在干净的 `ubuntu-latest` 与 `windows-latest` 环境自动验证 `pip install .`、`ofaf --help`、普通与 `python -O` 全量单测、AST 零裸 `assert`、纯 LF 换行与 Studio 离线/JS 语法校验
- [x] PR #1（`@fanhuahrg`）与 PR #2 已合入并发布 `v0.1.0`：覆盖多主体与 30 人合照边界加固（四点矩形、合照集群隔离阈值、`head_eye` 可选跳过仅标 `Body` 的正样本、L2 三态复核）与真实无头 Chrome 逐按钮手感验收

---

## 二、当前仍缺与待推进事项（按优先级排序）

### P0 · 首批 50 张探路审核与跨品牌联调
- [ ] **首批 50 张手工标注探路包人工复核与打包**：在 `ofaf studio` 中完成首轮真人复核与打码确认，产出首个受控只读 `.tar` 包交付跨品牌合作方联调
- [ ] **跨品牌下游零改格式读入验收**：验证索尼 A7R5 等下游链路直接消费 `ofaf export`（`YOLO / COCO`）产物并反馈实测痛点

### P1 · Phase 1 380 张首期试点闭环
- [ ] **共建者对齐与 Tier 2 受控池搭建**：与首批摄影师/相机开发者敲定分工、半页《受控使用轻承诺》与私有受控快照存储方式（如私有只读网盘/对象存储）
- [ ] **首批 ≥12 个合规 `shoot_id` 扩至 380 张**：凑齐约 250 张正样本（远景冷启/背影大全景/动态微糊/侧脸残头/多人多画风）+ 130 张 10 大类困难负样本
- [ ] **30 张双人交叉盲标互审**：核对 `Head IoU ≥ 0.85`、`Eye 中心一致性 ≥ 90%`、多主体眼框归属一致率 `≥ 98%`、毛爪/玩偶误标 `0`，将暴露出的边界案例固化为 `01_annotation_sop.md v1.0`
- [ ] **封存社区开放评测基准 `community_eval_v0`**：锁定 2–3 个独立场次（70–80 张）并产出首份双口径 `audit_report.md`
- [ ] **跨品牌下游消费联调**：至少 2 条不同品牌/架构消费链路零手工改格式读入 `ofaf export` 产物并完成首轮基准对齐

### P2 · Phase 2 规模化与可选增强（试点跑顺后再启动）
- [ ] **可选标准开源嵌入后端插件**：在可选依赖 `[dedup]` 下接入 Apache-2.0 / MIT 开源视觉编码器（如 DINOv2 / OpenCLIP）提升大规模跨场次聚类精度
- [ ] **轻量洁净 PC 预标注工具评估**：当纯干净人工复核框累计过 1,000–1,500 张后，评估基于 Apache-2.0 / MIT 标准高分架构（如 RT-DETR v2 / D-FINE / YOLOX）训练本地预标注插件，配合 `ofaf studio` 审核模式提速 3–5×（附 10% 无预标盲抽监控确认偏误）
- [ ] **可选瞳孔中心自动补齐研究（不增加人工标注负担）**：人工标注维持只画 `Body / Head / Eye` 矩形框；后续探索通过大模型预标或轻量关键点算法自动补齐大眼白偏心瞳孔/深嵌眼网心定位

---

## 三、下游消费与跨品牌生态（独立维护）

`OpenFurryAF-Data` 严格保持平台与硬件中立，不绑定单一厂商模型拓扑或固件：

- **Nikon EXPEED 7 机内对焦**：[FurryKON](https://github.com/ye602a/FurryKON)（独立仓，下游参考消费方之一，后续 `V3.5 / V4 / V5` 样本扩充与配比研究拟单向消费本上游规范与合规脱敏池）
- **Sony / Canon / Fujifilm 等其他品牌**：开放共建，欢迎使用标准 `YOLO / COCO` 导出格式对接并登记生态案例
