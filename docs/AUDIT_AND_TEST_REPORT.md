# minbpe-fast-studio 独立审查与测试报告

审查日期为 2026-11-27，时区为 Asia/Taipei。

## 发布决定

**GO，可以发布当前 GitHub 源码候选版本。** 后端、前端、密封基准、API 契约、上游完整性和 Chromium 交互验收均达到本次检查条件。当前 Git 是尚无提交的 `main`，发布候选集按 Git 忽略规则取自工作区。

判断范围是源码发布和本地工作台。速度数据来自本机单次 CPU 运行。浏览器实测覆盖 Chromium 的模拟桌面、平板和手机视口，其他浏览器内核、真实移动设备及公网负载属于独立范围。pytest 输出有一条 Starlette 对 TestClient 使用 httpx 的弃用提示。

## 技术、安全和契约

| 发现 | 修复及验证 |
| --- | --- |
| **合并平局和复杂度。** 原 `_pop_best_basic_pair` 与 `_pop_best_regex_pair` 都能按最早出现位置处理频次平局，但反复扫描平局和候选词块随数据分布增加工作量。 | 两个训练器共用相邻对索引和按频次、首个活跃位置排序的堆。Regex 按首次出现顺序索引去重词块并加权。重叠对从左到右合并，下游候选只更新受影响的相邻边。对索引所覆盖的 N 个字节，相邻对维护为 O(N log N)，正则切分和词表字节构造单独计量。101 个确定性语料在 Basic 和 Regex 下分别与固定上游比较，覆盖平局、重叠和词表耗尽。两组密封训练逐项对齐有序 merges 和 vocab。[训练器](../backend/minbpe_studio/fast_bpe.py#L72) |
| **初次测量遗漏了空白的实际编码。** 原安全计时在发现特殊标记后返回。独立执行 64 KiB 普通空白编码时，首轮为 426.56 ms。 | 对长块的重复字节，只有当重复对排名领先时才批量合并。余下候选由链式堆继续排序。新增上游及 tiktoken 长空白回归。最终同机测得普通空白编码 50.9742 ms，含注册标记的拒绝路径为 7.0414 ms。[长块编码器](../backend/minbpe_studio/fast_bpe.py#L164) |
| **GPT-4 原始字节与模型生命周期。** 之前的模型加载会在读到无效记录时留下部分已修改状态。特殊 token 克隆也重复构建了大型普通词表。 | 完整校验 JSON 模型、字节置换、合并引用和特殊 ID 后安装状态。保存通过同目录临时文件替换成品。克隆共享模型表，拥有独立 LRU 和特殊 token 映射。逐一检查 100,256 个普通 token 的原始字节和 5 个内置特殊 token，比较有序 merges、byte shuffle、decode、保存加载和失败后的状态。最终额外比较 185,726 个输入，工作台、固定 minbpe 及 tiktoken 0.14.0 的 ID 序列一致。[GPT-4 实现](../backend/minbpe_studio/fast_bpe.py#L584) |
| **偏移、流式 EOF 和 U+FFFD 计数。** 原偏移按长度累加，流式预览也会遗漏 EOF 产出。输入中本来就有的 U+FFFD 会被计为解码损坏。 | 令 token 字节逐段匹配实际输入，半开字节范围和码点范围同时验证。前端实际使用 Array.from 做高亮。比较分别计数两种解码引入的替代字符，并返回 flush_text。EOF 残留、CJK、emoji、ZWJ、字面 U+FFFD 和超出 120 步的预览都有对应回归。[偏移映射](../backend/minbpe_studio/fast_bpe.py#L697) · [流式解码](../backend/minbpe_studio/stream_decoder.py#L48) |
| **特殊 token 策略与请求隔离。** 诊断分支曾与正常编码共享跨请求缓存，自定义诊断 token 也能覆盖内置映射。 | 拒绝策略使用显式 SpecialTokenDisallowedError，并用 python -O 子进程验证。识别策略按长度从长到短匹配。自定义诊断 token 保留内置 ID，动态匹配模式和 API LRU 均按请求隔离。同一请求仍复用重复词块。[策略诊断](../backend/minbpe_studio/security.py) |
| **限制与错误信封。** 原 UTF-8 校验发生在 JSON 分析后，训练语料无法达到目标词表时，上游异常会变为 500。旧 OpenAPI 对 POST 只显示 200 和默认 422。 | 在解析前按到达的字节限制 JSON 请求体，之后校验 UTF-8 输入或 token ID 展开字节。四个 POST 接口实测返回 413。流请求明确接受一种输入，最多 10,000 个 ID。不可达词表通过 400 INSUFFICIENT_PAIRS 反馈。422 删除输入值和未知字段名，500 返回固定信封。CORS 采用精确 HTTP(S) 源白名单，默认两个回环源且禁用凭据。上游实时对比限 GPT-4 的 32,768 字节输入，超出时返回 null。[API 实现](../backend/minbpe_studio/api.py#L72) · [契约](API_CONTRACT.md) |
| **封装和指标来源。** 模块先前依赖全局 minbpe 导入搜索及工作区路径。基准曾在编码第二份语料后读取首份语料的缓存命中数。 | Python wheel 包含固定上游的代码、MIT 声明和元数据，从解包后的 wheel 验证导入和八条 API 路径。缓存分子与分母都在 TinyShakespeare 编码结束时采样。计时用实测纳秒之比。流式基准比对完整原文，安全门禁同时检查最长匹配和普通空白编码。[打包配置](../backend/pyproject.toml) · [密封脚本](../benchmarks/run_sealed_benchmarks.py) |

## UX 简洁度

| 审查维度 | 行为和验收 |
| --- | --- |
| 1 · 系统决定默认值 | 中日韩和 emoji 样例随 presets 返回即启动分析。健康检查和基准报告各自读取。默认 GPT-4、拒绝注册特殊 token，训练词表默认 280。 |
| 2 · 逐步披露 | Options、token inspector 和 Inspect Raw JSON 关闭时使用 inert，也从辅助技术的导航范围移除。 |
| 3 · 自动执行 | 输入变动后 160 ms 去抖，tokenization 和 stream decode 同步更新。切换预设即请求。安全页三种探针均可一键运行。 |
| 4 · 一致性 | 四个标签页共用键盘焦点规则，ArrowLeft、ArrowRight、Home 和 End 均可激活。按钮、预设和错误采用一致状态。移动端预设压缩为两行。 |
| 5 · 可逆性 | 点击已选 token 或按 Escape 收起 inspector。Play Stream 与 Pause 保留当前位置。Clear → Confirm Clear → Undo Clear 恢复原文及编码器选项。 |
| 6 · 不中断输入 | 行内显示校验及网络失败。编辑变化取消在途请求并清除旧分析。浏览器人为延迟旧响应后，最新输入仍胜出。 |
| 7 · 常用操作 | 一键复制当前 IDs、点选预设、单步播放和重置。确认清空可取消。真实浏览器验证了剪贴板与焦点恢复。 |
| 8 · 自明反馈 | 已到达和未组装的字节用十六进制标识。并排输出按各自播放进度计数 U+FFFD。超出 token ribbon 或流预览限制时显示实际总数。 |

## 按状态转换审查动效

| 状态转换 | 行为和验收 |
| --- | --- |
| 出现 | 活动页、操作结果、提示和错误使用短距离淡入。几何位置可在动效开启时快速重定向。 |
| 消失 | Drawer 和披露区保留内容到关闭过渡，同时立即退出交互范围。切出标签页即时停止当前流播放。 |
| 移动 | 分段指示器通过 translateX 和 translateY 跟随活动标签。连续按键后，最终指示器和活动标签边缘的差异在 1 px 内。 |
| 尺寸 | 视口变化重新测量指示器。开合使用 grid-template-rows，布局计算发生在披露区。其他移动、缩放和淡入用 transform、scale、translate、rotate 或 opacity。 |
| 内容替换 | 码点检视保持原文行宽，新增高亮轮廓和背景。流展示实际字节到达，字符在缓冲字节齐备后出现。 |
| 图标替换 | 主题、播放和复制图标共用固定图标槽，以 opacity 切换。切换 Play Stream/Pause 保持按钮宽度。 |
| 数字变化 | useAnimatedNumber 由 requestAnimationFrame 驱动并可中断。时长读取 CSS 变量，立方缓出与 --ease-apple 对齐，数字用等宽数字字形。 |
| 按压 | 可用控件在允许动效时轻微缩放。 |
| 悬停 | 边框或文字颜色直接反馈，控件位置保持稳定。 |
| 加载 | 编辑区保持可用，分析区报告更新，过期请求结束时不会清除新请求的状态。 |
| 完成 | 训练条按真实耗时相对缩放。播放完成时清理 pending 显示，预览提交到达后的最终文本。 |
| 出错 | 失败显示在对应操作旁边，调整输入后能继续处理。 |

CSS 动效仅在 `prefers-reduced-motion: no-preference` 下启用。减弱动态效果时切换状态即时呈现，数字动画在偏好变更时取消。手动流播放和逐步控制在两种设置下均可用。主题策略使用 `light-dark()` 与 `color-scheme` meta。在延迟应用脚本的测试中，已保存的深色主题在 React 挂载前生效。三种尺寸、两种主题及两种动态效果设置的 12 组验证覆盖全部四个标签页。375 px 超长连续文本也通过页面宽度和预览校验。六张截图已用当前构建刷新。[截图](screenshots/)

## 上游完整性与隐私

从 GitHub 固定提交分别获取十个文件的 Git blob SHA-1。工作区开始时有九个非空文件采用 CRLF。它们的 LF 内容全部匹配上游，且审查前后十个文件的磁盘原始哈希完全相同。仓库根的 `.gitattributes` 令首次 Git 入库时以 LF 生成上游 blob，`git hash-object` 的实际输出与十个官方 blob 完全一致。`UPSTREAM_META.json` 的仓库、提交和 MIT 声明相符。根 LICENSE 和上游 LICENSE 均含 `Copyright (c) 2024 Andrej`。[固定上游提交](https://github.com/karpathy/minbpe/tree/1acefe89412b20245db5a22d2a02001e547dc602)

Git 候选文件包含本报告时共 67 个。以 UTF-8 文本和图片元数据检查个人联系标识、本地盘符、家目录、指定代理端口、凭据格式及 PEM 标头，并检查发布截图中可见的文字，发现 0 个泄露候选。上游 MIT 署名和其公开维基百科文本夹具携带各自原有的公开人名。已在双语 README 补充文章、贡献记录和 CC BY-SA 4.0 来源署名。[Wikimedia 内容许可与署名条款](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content)

```text
Release candidates: 67 (61 UTF-8 text, 6 PNG)
Tracked files: 0
Privacy candidates: 0
LICENSE: f9d8555cce21590a0db7eb4999d9eb72428a8ae3 (match)
requirements.txt: c46ba631a926bb3951448e8c13e84da3e08dfa9d (match)
minbpe/__init__.py: d659f528690d84a9183e4fce128bef451911098f (match)
minbpe/base.py: 65cc45cf9b08b29b884f4f8b74abdb3cbe2c7e9d (match)
minbpe/basic.py: 9bc5ab76c66d2e317121a1069b9a801ee77a0514 (match)
minbpe/gpt4.py: fcc65500e9b332de9517a9f48ce93e762757470f (match)
minbpe/regex.py: 9ed78e4334881eb75f42de3501d6d7434037bdad (match)
tests/__init__.py: e69de29bb2d1d6434b8b29ae775ad8c2e48c5391 (match)
tests/test_tokenizer.py: 6dda21237af6e5e9a48779306131f5bf0a182e59 (match)
tests/taylorswift.txt: ffbd657dedddb3b41121092492242453e6b17cad (match)
Upstream: 10/10 canonical blob IDs match, 10/10 raw blobs match the audit starting state.
```

## 密封基准实测

四道门禁通过。五个语料的输入大小及 SHA-256、全部指标和判断保存在 [test_metrics.json](test_metrics.json)。双语 README 各九行实测数据与此次 JSON 一致。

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

## 实际执行命令

环境为 Windows，Python 3.12.15，FastAPI 0.165.0，Pydantic 2.14.4，tiktoken 0.14.0，Node 24.14.0，npm 11.9.0。CPU 测试使用已经存在且哈希校验通过的 cl100k_base 词表缓存。Python 本地联调和浏览器使用回环套接字，npm audit 使用官方注册表。

```powershell
.\.venv\Scripts\ruff.exe check backend\minbpe_studio backend\scripts tests\backend benchmarks
.\.venv\Scripts\mypy.exe --config-file backend\pyproject.toml backend\minbpe_studio backend\scripts tests\backend benchmarks
.\.venv\Scripts\python.exe -m pytest tests\backend -v
.\.venv\Scripts\python.exe benchmarks\run_sealed_benchmarks.py
.\.venv\Scripts\python.exe backend\scripts\export_openapi.py

Push-Location frontend
npm test
npm run build
npm audit --registry=https://registry.npmjs.org --json
Pop-Location
```

### 终端输出

以下为实际终端输出。工作区绝对路径替换为 `<repo>`。

#### Ruff、mypy 和密封基准

```text
All checks passed!
Success: no issues found in 17 source files
[OK] Sealed 3-tier benchmark report written to docs/test_metrics.json (overall_pass=True)
```

#### pytest

```text
============================= test session starts =============================
platform win32 -- Python 3.12.15, pytest-9.2.0, pluggy-1.7.0 -- <repo>\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: <repo>
configfile: pytest.ini
plugins: anyio-4.16.0, asyncio-1.5.0
asyncio: mode=Mode.AUTO, debug=False, asyncio_default_fixture_loop_scope=function, asyncio_default_test_loop_scope=function
collecting ... collected 25 items

tests/backend/test_api_and_openapi.py::test_all_api_endpoints_and_openapi_exact_sync PASSED [  4%]
tests/backend/test_api_and_openapi.py::test_strict_request_limits_and_error_redaction PASSED [  8%]
tests/backend/test_api_and_openapi.py::test_streamed_json_body_limit_covers_absent_content_length PASSED [ 12%]
tests/backend/test_api_and_openapi.py::test_cors_is_an_exact_allowlist PASSED [ 16%]
tests/backend/test_api_and_openapi.py::test_stream_input_bounds_flush_and_request_cache_isolation PASSED [ 20%]
tests/backend/test_bug_repros_and_fixes.py::test_bug1_gpt4_special_token_decode_keyerror_fixed PASSED [ 24%]
tests/backend/test_bug_repros_and_fixes.py::test_bug2_gpt4_save_and_load_roundtrip_fixed PASSED [ 28%]
tests/backend/test_bug_repros_and_fixes.py::test_gpt4_special_clone_keeps_encoding_state_and_has_its_own_cache PASSED [ 32%]
tests/backend/test_bug_repros_and_fixes.py::test_bug3_none_raise_is_immune_to_python_minus_o PASSED [ 36%]
tests/backend/test_bug_repros_and_fixes.py::test_bug4_prefix_shadowing_special_tokens_fixed PASSED [ 40%]
tests/backend/test_bug_repros_and_fixes.py::test_bug5_streaming_multibyte_utf8_eliminates_fffd PASSED [ 44%]
tests/backend/test_security_and_dos.py::test_lru_chunk_cache_hits_and_bounded_capacity PASSED [ 48%]
tests/backend/test_security_and_dos.py::test_security_check_detects_shadow_and_bounds_whitespace_latency PASSED [ 52%]
tests/backend/test_stream_decoder_and_offsets.py::test_byte_and_codepoint_offsets_align_with_emoji_and_cjk PASSED [ 56%]
tests/backend/test_stream_decoder_and_offsets.py::test_incremental_decoder_handles_valid_splits_and_orphan_tail PASSED [ 60%]
tests/backend/test_stream_decoder_and_offsets.py::test_literal_replacement_character_and_cjk_are_counted_correctly PASSED [ 64%]
tests/backend/test_upstream_parity.py::test_training_merges_and_encoding_exact_parity PASSED [ 68%]
tests/backend/test_upstream_parity.py::test_fast_gpt4_exact_tiktoken_cl100k_parity[] PASSED [ 72%]
tests/backend/test_upstream_parity.py::test_fast_gpt4_exact_tiktoken_cl100k_parity[?] PASSED [ 76%]
tests/backend/test_upstream_parity.py::test_fast_gpt4_exact_tiktoken_cl100k_parity[hello world!!!? (\uc548\ub155\ud558\uc138\uc694!) lol123 \U0001f609] PASSED [ 80%]
tests/backend/test_upstream_parity.py::test_fast_gpt4_exact_tiktoken_cl100k_parity[def f(a, b=42):\n    return {'\u4f60\u597d': [1, 2, 3]}] PASSED [ 84%]
tests/backend/test_upstream_parity.py::test_fast_gpt4_exact_tiktoken_cl100k_parity[64-kib-whitespace] PASSED [ 88%]
tests/backend/test_upstream_parity.py::test_fast_gpt4_exact_tiktoken_cl100k_parity[TAYLORSWIFT] PASSED [ 92%]
tests/backend/test_upstream_parity.py::test_weighted_ties_overlaps_and_changed_first_occurrences PASSED [ 96%]
tests/backend/test_upstream_parity.py::test_all_gpt4_rank_bytes_and_recovered_merges PASSED [100%]

============================== warnings summary ===============================
.venv\Lib\site-packages\fastapi\testclient.py:1
  <repo>\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================= 25 passed, 1 warning in 42.70s ========================
```

#### Vitest、TypeScript 和 Vite

```text
> minbpe-fast-studio-ui@0.1.0 test
> vitest --run


 RUN  v4.1.12 <repo>/frontend


 Test Files  1 passed (1)
      Tests  6 passed (6)
   Start at  22:27:48
   Duration  366ms (transform 53ms, setup 0ms, import 75ms, tests 29ms, environment 0ms)


> minbpe-fast-studio-ui@0.1.0 build
> tsc --noEmit && vite build

vite v6.4.6 building for production...
transforming...
✓ 1587 modules transformed.
rendering chunks...
computing gzip size...
dist/index.html                   0.79 kB │ gzip:  0.45 kB
dist/assets/index-dq3vBXsv.css   12.94 kB │ gzip:  3.56 kB
dist/assets/index-aon1CbLj.js   266.28 kB │ gzip: 81.34 kB
✓ built in 2.07s
```

#### npm audit

```json
{
  "auditReportVersion": 2,
  "vulnerabilities": {},
  "metadata": {
    "vulnerabilities": {
      "info": 0,
      "low": 0,
      "moderate": 0,
      "high": 0,
      "critical": 0,
      "total": 0
    },
    "dependencies": {
      "prod": 5,
      "dev": 144,
      "optional": 53,
      "peer": 0,
      "peerOptional": 0,
      "total": 148
    }
  }
}
```

#### Chromium 回环验证

```text
Chrome/158.0.8127.88 · production bundle + live FastAPI
PASS width=1440 theme=light motion=no-preference · all four tabs
PASS width=1440 theme=light motion=reduce · all four tabs
PASS width=1440 theme=dark motion=no-preference · all four tabs
PASS width=1440 theme=dark motion=reduce · all four tabs
PASS width=768 theme=light motion=no-preference · all four tabs
PASS width=768 theme=light motion=reduce · all four tabs
PASS width=768 theme=dark motion=no-preference · all four tabs
PASS width=768 theme=dark motion=reduce · all four tabs
PASS width=375 theme=light motion=no-preference · all four tabs
PASS width=375 theme=light motion=reduce · all four tabs
PASS width=375 theme=dark motion=no-preference · all four tabs
PASS width=375 theme=dark motion=reduce · all four tabs
PASS codepoint highlight, Escape, Clear/Confirm/Undo, clipboard, pending bytes, pause/resume
PASS stale-response cancellation and inline error recovery
PASS narrow-view long-text containment and preview limits
PASS pre-React stored theme, system fallback, no runtime exceptions or dialogs
```

#### OpenAPI、README、额外逐 ID 对比与离线 wheel

```text
OpenAPI: exact UTF-8 byte match for 8 endpoints
OpenAPI SHA-256: e9daf39109fd6baacecd7e550b3b021b9652e793d64b7087b3cbd5893d7c26d5
Parity: 185,726 vectors, 0 differences vs tiktoken 0.14.0 or pinned minbpe
Ranks: 100,256 byte values, 5 registered specials
README.md: 9 benchmark rows and gate verdict match docs/test_metrics.json
README.zh.md: 9 benchmark rows and gate verdict match docs/test_metrics.json
../.cache/audit/wheel\minbpe_fast_studio-0.1.0-py3-none-any.whl
Offline wheel: 7 upstream source and attribution entries, 8 API routes
```
