# 自动化测试与红队门禁

在仓库根目录运行同一套 `unittest`，检查普通模式与关闭断言的优化模式。测试使用合成图片和临时清单。需要项目依赖、可绑定的本机回环端口，以及带内置 `fetch` 的 Node.js 才能完整执行工作台交互用例。

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests -v
python -O -m unittest discover -s tests -v
```

| 测试模块 | 验证内容 |
| --- | --- |
| `test_contracts_and_ingest.py` | 授权缺失、EXIF 转正、元数据清除、原片预标匹配、匿名命名、损坏图片、失败回滚和撤回 |
| `test_import_and_lint.py` | YOLO、COCO、X-AnyLabeling 导入，眼框归属歧义、第三只眼、负样本含框、越界、图片校验和抽样质检图 |
| `test_split_dedup_and_spi.py` | 精确去重、跨场次集群隔离、评测锁定、权重归一化、外部特征与质检提示格式 |
| `test_audit_and_export.py` | 重采样后的配比偏差、跨集泄漏、审核门禁、退回图片排除、确定性导出及失败时保护旧目录 |
| `test_cli_e2e_and_redteam.py` | 子进程对比两种 Python 模式的工作流、退出码和错误 JSON，检查非法参数、路径、异常清单、坏图及裸断言 |
| `test_studio_server.py` | 本机服务与页面调用、保存和打码撤销、标注审核与打包、8 个对照层上限、显隐键与难负例弹窗隔离、浏览器启动选项 |
| `test_release_and_watermark.py` | 64 位频域盲水印嵌入提取（JPEG 重压缩/降分辨存活、误报与错密钥拦截）、`seal-release` / `verify-watermark` 门禁与台账溯源、零真图合成体验包生成与体检 |

工作台交互测试用 Node.js 执行实际页面脚本，以简化的 DOM 和画布对象连接真实回环服务。浏览器启动测试拦截 `webbrowser.open`，检查默认、`--no-open` 和 `--open` 在文本与 JSON 输出下的调用情况。缺少 Node.js 或内置 `fetch` 时，交互用例会跳过。检查两次运行的失败、错误和跳过计数，另行在真实浏览器验收排版、鼠标绘框和输入法行为。
