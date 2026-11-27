# minbpe-fast-studio

基于 [karpathy/minbpe](https://github.com/karpathy/minbpe) 的本地 BPE 工作台，提供精确的合并训练、Unicode 码点定位、UTF-8 流式解码对照和特殊 token 策略检查。界面支持深浅主题和桌面、平板、手机布局。

[English README](README.md) · [API 契约](docs/API_CONTRACT.md) · [使用指南](docs/USAGE_GUIDE.md) · [数据集](datasets/README.md) · [审查和测试报告](docs/AUDIT_AND_TEST_REPORT.md)

## 引擎与交互

| 上游行为 | 工作台行为 |
| --- | --- |
| 每轮合并重新扫描活跃的 token 序列 | 使用加权的相邻对索引，按频次选择合并对，平局时按最早活跃位置处理。索引管理对所索引字节的复杂度为 O(N log N)。 |
| 常见词块重复编码，长块在合并后反复扫描 | 用有界缓存复用编码结果。长块由链式堆处理，连续相同字节有快速路径。API 缓存按请求隔离。 |
| 分别解码跨字符边界的 token 会插入 U+FFFD | 缓冲解码器跨 token 组装 UTF-8 字节，在 EOF 冲刷残留，界面并排展示两种输出。 |
| 特殊 token 拒绝策略依赖 Python 断言 | 拒绝策略显式抛出运行时异常，识别策略先匹配更长的注册 token。 |
| GPT-4 封装缺少模型读写 | 支持 GPT-4 原始字节及特殊 token 解码、模型 JSON 的校验和往返，以及码点偏移定位。 |

启动后自动分析中日韩文本和 emoji 样例。Options 可调整编码器或特殊 token 策略。点击 token 可标出对应原文范围。训练、安全和基准页面分别提供本机实测、策略探针及上一次生成的基准结果。

## 密封基准实测

下表为同一台机器的一次 CPU 运行。五个外部输入的名称、大小、SHA-256 及门禁结果见 [test_metrics.json](docs/test_metrics.json)。

| 层级 | 输入 | 实测数据 | 正确性 |
| --- | --- | --- | --- |
| 1A · TinyShakespeare 训练 | 60,000 B · 词表 360 · 104 次合并 | 1510.977 → 21.102 ms · 71.60× | 通过 · 合并顺序和词表一致 |
| 1A · Requests models.py 训练 | 41,462 B · 词表 340 · 84 次合并 | 905.991 → 33.067 ms · 27.40× | 通过 · 合并顺序和词表一致 |
| 1B · TinyShakespeare 全文 | 1,115,394 B · 301,829 tokens | 1520.63 ms · 716.3 KiB/s · 命中率 94.20%（247,940 次） | 通过 · 与 tiktoken cl100k_base 逐 ID 一致 |
| 1B · Requests sessions.py 编码 | 34,072 B | 155.66 → 57.98 ms · 2.68× | 通过 · 与上游 GPT-4 逐 ID 一致 |
| 2 · Unicode Emoji 样本 | 6,834 tokens | 931 → 0 U+FFFD | 通过 · 还原原文 |
| 2 · 《全唐诗》节选 | 25,707 tokens | 13,839 → 0 U+FFFD | 通过 · 还原原文 |
| 3 · 特殊 token 拦截 | 64 KiB 空白和已注册标记 | 7.0414 ms | 通过 · 标记被拦截 |
| 3 · 普通空白编码 | 64 KiB 空白和普通单词 | 50.9742 ms | 通过 · 编码成功 |
| 3 · 运行时策略与模型 | Python 优化模式、最长前缀、特殊 token 解码和模型往返 | — | 通过 · 各项通过 |

4 道门禁全部通过，`overall_pass = true`。

## 本地启动与验证

使用 Python 3.12 和前端工具支持的 Node 版本。首次加载 cl100k_base 可能读取 tiktoken 的公开词表资源。离线启动和验证时，`TIKTOKEN_CACHE_DIR` 需指向已经填充的缓存。

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e .\backend[dev]
.\.venv\Scripts\ruff.exe check backend\minbpe_studio backend\scripts tests\backend benchmarks
.\.venv\Scripts\mypy.exe --config-file backend\pyproject.toml backend\minbpe_studio backend\scripts tests\backend benchmarks
.\.venv\Scripts\python.exe -m pytest tests\backend -v
.\.venv\Scripts\python.exe benchmarks\run_sealed_benchmarks.py
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m uvicorn minbpe_studio.api:app --host 127.0.0.1 --port 8000
```

在第二个终端运行前端。

```powershell
cd frontend
npm ci
npm test
npm run build
npm audit --registry=https://registry.npmjs.org --json
npm run dev
```

## 归属

上游快照位于 `backend/upstream_baseline/`，对应 [karpathy/minbpe 提交 1acefe8](https://github.com/karpathy/minbpe/tree/1acefe89412b20245db5a22d2a02001e547dc602)。上游 MIT 声明保留 `Copyright (c) 2024 Andrej`。项目的 [LICENSE](LICENSE) 包含上游归属声明。[外部语料来源](datasets/README.md)


`backend/upstream_baseline/tests/taylorswift.txt` 是英语维基百科条目的测试快照。文本归属该条目的贡献者，采用 CC BY-SA 4.0，快照由上游提交固定。[Taylor Swift 条目](https://en.wikipedia.org/wiki/Taylor_Swift) · [贡献记录](https://en.wikipedia.org/w/index.php?title=Taylor_Swift&action=history) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
