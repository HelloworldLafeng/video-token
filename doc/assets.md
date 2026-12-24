# 服务器资产登记

路径相对于服务器的仓库根目录。首次克隆后可执行 `mkdir -p assets/models assets/datasets` 创建目录。多个实验共用这些位置，Git 忽略整个 `assets/`。

下表是准备脚本使用的位置和版本。服务器已读取的资产见文末运行登记。

| 资产 | 用途 | 来源 | 计划位置 | 状态与版本 |
|---|---|---|---|---|
| LLaVA-OneVision Qwen2 7B OV | 主模型 | [模型卡](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf) | `assets/models/llava-onevision-qwen2-7b-ov-hf/` | 锁定 0d506805 |
| 024 Qwen2.5-VL-7B-Instruct | 三种记忆方法共用 OVO-Bench 和 Qwen 原生双帧编码 | [模型卡](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) · [锁定文件](../exp/024-qwen-ovo/sources.json) | `assets/models/Qwen2.5-VL-7B-Instruct/`，依赖和断点在 `assets/runs/024/` | 模型 cc594898，HERMES 8d699b16，FluxMem 6fdbf65b，待服务器核验 |
| 025 EPM 诊断 | 复用 024 的 Qwen、OVO-Bench 和解码校验 | [四路检查与核验](../exp/025-epm-audit/README.md) | `assets/runs/025/` | 无新增模型或数据集。保留 024 归档，025 单独记录逐题输入与预测差异 |
| 026 逐帧 VASTER | 复用 024 的 Qwen2.5-VL-7B-Instruct、依赖和 OVO-Bench | [单组全量测量](../exp/026-qwen-single/README.md) | `assets/runs/026/` | 不增加模型或数据集。单独保存逐视频测量断点，回传单行 CSV 和逐题 JSON |
| StreamingBench | 500 个视频，2,500 道实时视觉选择题 | [官方项目](https://streamingbench.github.io/) | `assets/datasets/streamingbench/` | 标注与视频锁定 48872fa7。旧视频有过释放，027 按缺失清单恢复，复用既有标注、视频和校验通过的分卷 |
| 027 跨数据集复测 | OneVision 五组与 Qwen2.5-VL 三组 | [准备和运行](../exp/027-streamingbench/README.md) | 复用两种模型和 024 依赖，断点在 `assets/runs/027/` | 首次已恢复 301–350 卷。sample_332 后半段抽查视频包全零。沿用 499 段有效集时保留损坏原件并复用同卷其余 49 段。逐卷暂存，默认另留 40 GiB |
| OVO-Bench | 用 9 个任务的 1,468 道选择题验证 | [官方项目](https://joeleelyf.github.io/OVO-Bench/) | `assets/datasets/ovo-bench/` | 视频 fec29e33，标注 c34093f9 |
| MLVU-Dev | 023 七项选择题消融 | [MLVU/MVLU](https://huggingface.co/datasets/MLVU/MVLU) · [分批下载说明](../scripts/mlvu/README.md) | `assets/datasets/mlvu/MLVU/` | 锁定 06ddc388。两批 2,174 题已完成，逐题记录、稀疏位置与总表已归档。视频可按 [023 的释放流程](../exp/023-mlvu/README.md) 分批回收。027 不读取 MLVU |
| 013 解码子集 | 从 012 按来源及前缀长度选取 16 个原视频，不需要模型权重 | [选取及校验协议](../exp/013-decode/README.md) | 复用 `assets/datasets/ovo-bench/`，可选 NVDEC 解码依赖位于 `assets/runs/013/deps/` | CPU 使用公共 PyAV 13.1.0，NVDEC 子进程使用单独的 PyAV 16.0.1，运行时登记 |
| 014 全量 AUTO-8 | 复用 007/011 官方模块、公共 OneVision 7B 和 512 个 OVO 原视频 | [验证与测速协议](../exp/014-auto8/README.md) | `assets/runs/014/` | PyAV 13.1.0，验证记录及逐方法逐视频断点留在服务器，不缓存 RGB 视频 |
| 015 比例对照 | 读取 014 已核验的输入和 32+32 原始记录，仅新增 16+48 与 48+16 | [预算与排队方式](../exp/015-anchor-ratio/README.md) | `assets/runs/015/` | 无新模型和数据集，分组独立保存断点 |
| 016 KeyDiff 空间覆盖 | 复用 001/002 的 OneVision 7B 和 StreamingBench 实时理解子集 | [记录格式](../exp/016-keydiff-coverage/README.md) | `assets/runs/016/` | 各视频保存预测、时间戳、逐窗选择及完整 16 帧块的网格计数，无需额外模型 |
| 017 评分器对照 | 复用主模型和 016 的 StreamingBench 有效集 | [轨迹与绘图数据](../exp/017-keydiff-temporal/README.md) | `assets/runs/017/` | 服务器保留逐窗明细和预选帧，Git 回传统计与绘图用缩略图 |
| 018 选点端点 | 复用 014 的 OneVision 7B、OVO-Bench、AUTO-8 校验与 32+32 预测 | [核验与运行协议](../exp/018-anchor-endpoints/README.md) | `assets/runs/018/` | 仅新增 64+0 和 0+64，无新模型或数据集。缺少旧校验记录时在此重建输入校验 |
| 019 视觉 token 预算 | 复用 014 的 OneVision 7B、OVO-Bench、AUTO-8 校验、每窗 64 个位置的逐题预测与耗时 | [运行协议](../exp/019-visual-budget/README.md) | `assets/runs/019/` | 每窗 16、32、128 个位置的断点分开保存。无新模型或数据集，缺少旧校验记录时在此重建输入校验 |
| 020 最近三帧 | 复用 019 的 OneVision 7B、OVO-Bench 和每窗 16 个位置的 R=3 结果 | [运行协议](../exp/020-recent3/README.md) | `assets/runs/020/` | 只运行 R=0。019 的逐视频断点用于核对稀疏位置，无新模型或数据集 |
| 021 仅近期帧 | 复用 014 的 OneVision 7B、OVO-Bench、AUTO-8 输入校验和完整系统预测 | [运行协议](../exp/021-recent-only/README.md) | `assets/runs/021/` | 三种近期读出共用一次回放，无新模型或数据集。新机器在此重建输入校验 |
| 022 模块成本 | 复用 014 的 OneVision 7B、OVO-Bench 和 AUTO-8 输入校验 | [测量口径与运行协议](../exp/022-module-cost/README.md) | `assets/runs/022/` | 无新增模型或数据集。逐视频原始记录在服务器，回传汇总、结果表及逐窗测量数组 |
| 023 MLVU 三组读出 | 复用 OneVision 7B，按批准备 MLVU-Dev 七项选择题 | [两批顺序与清理范围](../exp/023-mlvu/README.md) | `assets/runs/023/`，数据见 MLVU-Dev 行 | 待验证。保留七份标注、清单、逐视频断点、两批逐题结果和稀疏位置。视频可在远端结果核验后分批释放 |
| TAP-Vid | 可选的运动匹配定位诊断 | [官方仓库](https://github.com/google-deepmind/tapnet) | `assets/datasets/tap-vid/` | 按需准备，届时记录使用的子集和版本 |
| FluxMem 官方记忆模块 | 011 复用主模型和 OVO-Bench，仅取 fluxmem.py 与 utils.py | [官方仓库](https://github.com/ShareLab-SII/FluxMem/tree/6fdbf65b6f2af1a94ca41d542be5be86a565d338/models/qwen2-5-vl/src/qwen2_5_vl_fluxmem) | `assets/upstream/fluxmem/6fdbf65b6f2af1a94ca41d542be5be86a565d338/` | 按[文件哈希](../exp/011-fluxmem/upstream.json)校验，服务器运行时登记 |

## 007 基线准备

五种方法复用上述 7B 模型和 OVO-Bench 原始视频。Ours 与 Ours + Recent-3 只需仓库内代码。外部方法在 `assets/upstream/<方法>/<提交号>/` 缓存 ReKV、HERMES、MuKV 的必要源码，按[锁定文件](../exp/007-ovo-baselines/upstream.json)逐个校验 SHA-256。已验证范围见下表。

## 服务器读取记录

| 运行或资产 | 已验证范围 |
|---|---|
| 主模型 | 已用于服务器推理，revision `0d50680527681998e456c7b78950205bedd8a068` |
| streamingbench-excl332-0ffdc842fb | 实际读取 499 个视频，数据 revision `48872fa707124474ce4c5172ddc58efb8bc88058` |
| 002-streamingbench-excl332-8eaaad5753 | 复用 001 主模型与 StreamingBench，读取 499 个视频，排除 sample_332，版本见[汇总](../exp/002-position-history/results/streamingbench-excl332-8eaaad5753.json) |
| 003-streamingbench-excl332-809ca7564b | 复用 001 主模型与 StreamingBench，读取 499 个视频，排除 sample_332，版本见[汇总](../exp/003-visual-history/results/streamingbench-excl332-809ca7564b.json) |
| 004-streamingbench-excl332-e5dbcd8802 | 复用 001 主模型与 StreamingBench，读取 499 个视频，排除 sample_332，版本见[汇总](../exp/004-keydiff-aging/results/streamingbench-excl332-e5dbcd8802.json) |
| 005-streamingbench-excl332-66956c3987 | 复用 001 主模型与 StreamingBench，读取 499 个视频，排除 sample_332，版本见[汇总](../exp/005-anchor-scoring/results/streamingbench-excl332-66956c3987.json) |
| 006-streamingbench-excl332-80f16fc60f | 复用 001 主模型与 StreamingBench，读取 499 个视频，排除 sample_332，版本见[汇总](../exp/006-budget-allocation/results/streamingbench-excl332-80f16fc60f.json) |
| ovo-rt-bt-full-fps0.5-b776f49176 | ReKV / HERMES / MuKV / Ours / Ours + Recent-3 复用主模型，实读 OVO-Bench 512 个视频、1,468 题 · [b776f49176](../exp/007-ovo-baselines/results/ovo-rt-bt-full-fps0.5-b776f49176.json) |
| 008-ovo-rt-bt-full-fps0.5-BCD-e50072b56f | 复用 007 模型和 OVO 视频，512 个视频、1,468 题 · [e50072b56f](../exp/008-readout-ablation/results/ovo-rt-bt-full-fps0.5-BCD-e50072b56f.json) |
| 009-ovo-rt-bt-full-fps0.5-D-8bc6d6c56c | 复用 008 D 模型与 OVO 原视频，512 个视频、1,468 题 · [8bc6d6c56c](../exp/009-d-timing/results/ovo-rt-bt-full-fps0.5-D-8bc6d6c56c.json) · [CSV](../exp/009-d-timing/results/ovo-rt-bt-full-fps0.5-D-8bc6d6c56c.csv) |
| 010-ovo-rt-bt-full-fps0.5-EFG-b80a4034b8 | 复用主模型和 OVO 视频，512 个视频、1,468 题 · [b80a4034b8](../exp/010-temporal-cues/results/ovo-rt-bt-full-fps0.5-EFG-b80a4034b8.json) |
| 011-ovo-rt-bt-full-fps0.5-fluxmem-ov-918d756b1b | FluxMem 6fdbf65b6f · 主模型和 OVO 原视频，512 视频、1,468 题 · [918d756b1b](../exp/011-fluxmem/results/ovo-rt-bt-full-fps0.5-fluxmem-ov-918d756b1b.json) · [CSV](../exp/011-fluxmem/results/ovo-rt-bt-full-fps0.5-fluxmem-ov-918d756b1b.csv) |
| 012-ovo-rt-bt-full-fps0.5-E-858dd063d2 | Recent-3 E · 主模型和 OVO 原视频，512 视频、1,468 题 · [858dd063d2](../exp/012-e-timing/results/ovo-rt-bt-full-fps0.5-E-858dd063d2.json) · [CSV](../exp/012-e-timing/results/ovo-rt-bt-full-fps0.5-E-858dd063d2.csv) |
| 013-ovo-panel-fps0.5-main-78b6820fd9 | 仅复用 OVO 标注与 16 个原视频，NVDEC 通过 14/16 · [78b6820fd9](../exp/013-decode/results/ovo-panel-fps0.5-main-78b6820fd9.json) · [CSV](../exp/013-decode/results/ovo-panel-fps0.5-main-78b6820fd9.csv) |
| 014-ovo-rt-bt-full-fps0.5-auto8-2d0b7bb010 | 512 视频，71,688 帧逐帧核验通过，五方法各 1,468 题 · [2d0b7bb010](../exp/014-auto8/results/ovo-rt-bt-full-fps0.5-auto8-2d0b7bb010.json) · [CSV](../exp/014-auto8/results/ovo-rt-bt-full-fps0.5-auto8-2d0b7bb010.csv) |
| 015-ovo-rt-bt-full-fps0.5-auto8-split-deed277442 | 复用 014 的 AUTO-8 校验、主模型、512 个视频与 32+32 明细 · [deed277442](../exp/015-anchor-ratio/results/ovo-rt-bt-full-fps0.5-auto8-split-deed277442.json) · [CSV](../exp/015-anchor-ratio/results/ovo-rt-bt-full-fps0.5-auto8-split-deed277442.csv) |
| 016-streamingbench-excl332-keydiff-464647023a | 499 个视频、2,495 题，原始选择与计数在 assets/runs/016 · [464647023a](../exp/016-keydiff-coverage/results/streamingbench-excl332-keydiff-464647023a.json) · [折线图](../exp/016-keydiff-coverage/results/streamingbench-excl332-keydiff-464647023a-points.csv) · [热力图](../exp/016-keydiff-coverage/results/streamingbench-excl332-keydiff-464647023a-heatmaps.csv) · [逐视频](../exp/016-keydiff-coverage/results/streamingbench-excl332-keydiff-464647023a-videos.npz) |
| 017-streamingbench-excl332-kd-td-49aae21897 | 499 个视频、2,495 题，逐窗分数、选择、计时与示例在 assets/runs/017 · [49aae21897](../exp/017-keydiff-temporal/results/streamingbench-excl332-kd-td-49aae21897.json) · [准确率和耗时](../exp/017-keydiff-temporal/results/streamingbench-excl332-kd-td-49aae21897-points.csv) · [逐窗数据](../exp/017-keydiff-temporal/results/streamingbench-excl332-kd-td-49aae21897-windows.npz) · [坐标](../exp/017-keydiff-temporal/results/streamingbench-excl332-kd-td-49aae21897-examples.json) · [示例帧](../exp/017-keydiff-temporal/results/streamingbench-excl332-kd-td-49aae21897-examples.jpg) |
| 018-ovo-rt-bt-full-fps0.5-auto8-endpoints-4e51751b99 | 512 个视频、1,468 题，复用 014 预测，两个端点明细在 assets/runs/018 · [4e51751b99](../exp/018-anchor-endpoints/results/ovo-rt-bt-full-fps0.5-auto8-endpoints-4e51751b99.json) · [CSV](../exp/018-anchor-endpoints/results/ovo-rt-bt-full-fps0.5-auto8-endpoints-4e51751b99.csv) |
| 019-ovo-rt-bt-full-fps0.5-auto8-budget-91c03aaee6 | 512 个视频、1,468 题，复用 014 预测，三组预算明细在 assets/runs/019 · [91c03aaee6](../exp/019-visual-budget/results/ovo-rt-bt-full-fps0.5-auto8-budget-91c03aaee6.json) · [CSV](../exp/019-visual-budget/results/ovo-rt-bt-full-fps0.5-auto8-budget-91c03aaee6.csv) |
| 020-ovo-rt-bt-full-fps0.5-b16-recent0-224196a07c | 512 个视频、1,468 题，复用 019 的 16 组预测，纯稀疏组明细在 assets/runs/020 · [224196a07c](../exp/020-recent3/results/ovo-rt-bt-full-fps0.5-b16-recent0-224196a07c.json) · [CSV](../exp/020-recent3/results/ovo-rt-bt-full-fps0.5-b16-recent0-224196a07c.csv) |
| 021-ovo-rt-bt-full-fps0.5-recent-only-f3902bc769 | 512 个视频、1,468 题，复用 014 完整系统，三种近期读出明细在 assets/runs/021 · [f3902bc769](../exp/021-recent-only/results/ovo-rt-bt-full-fps0.5-recent-only-f3902bc769.json) · [CSV](../exp/021-recent-only/results/ovo-rt-bt-full-fps0.5-recent-only-f3902bc769.csv) |
| 022-ovo-rt-bt-full-fps0.5-modules-d86aef9ee5 | 512 视频、71,688 帧、1,468 个原始问题，逐视频记录在 assets/runs/022 · [d86aef9ee5](../exp/022-module-cost/results/ovo-rt-bt-full-fps0.5-modules-d86aef9ee5.json) · [CSV](../exp/022-module-cost/results/ovo-rt-bt-full-fps0.5-modules-d86aef9ee5.csv) · [逐窗数据](../exp/022-module-cost/results/ovo-rt-bt-full-fps0.5-modules-d86aef9ee5.npz) |
| mlvu-dev-b60aab73ad-a | 已读取 MLVU-Dev 06ddc388 的 820 题，594 个视频内容。视频按批周转，不保证常驻。[核验结果](../exp/023-mlvu/results/mlvu-dev-b60aab73ad-a.json) |
| mlvu-dev-b60aab73ad-b | 已读取 MLVU-Dev 06ddc388 的 1354 题，528 个视频内容。视频按批周转，不保证常驻。[核验结果](../exp/023-mlvu/results/mlvu-dev-b60aab73ad-b.json) |
| ovo-rt-bt-qwen25-fps0.5-d444e62a3c | Qwen2.5-VL-7B-Instruct cc594898，OVO 71,688 帧。逐视频记录在 assets/runs/024 · [d444e62a3c](../exp/024-qwen-ovo/results/ovo-rt-bt-qwen25-fps0.5-d444e62a3c.json) · [CSV](../exp/024-qwen-ovo/results/ovo-rt-bt-qwen25-fps0.5-d444e62a3c.csv) |
| ovo-epm-qwen-grid-check-1aac1acd93 | 复用 024 输入，70 段视频、389 次原始提问。[1aac1acd93](../exp/025-epm-audit/results/ovo-epm-qwen-grid-check-1aac1acd93.json) · [CSV](../exp/025-epm-audit/results/ovo-epm-qwen-grid-check-1aac1acd93.csv) |
| ovo-rt-bt-qwen25-single-929d055b28 | 复用 024 Qwen 权重和 OVO-Bench，512 段视频、71,688 个单帧网格。[929d055b28](../exp/026-qwen-single/results/ovo-rt-bt-qwen25-single-929d055b28.json) · [CSV](../exp/026-qwen-single/results/ovo-rt-bt-qwen25-single-929d055b28.csv) |
| streamingbench-rt-excl332-fps0.5-ccc0cb7c13 | StreamingBench 48872fa7 499 段、2,495 题，125,582 个采样帧。复用 OneVision 0d506805 与 Qwen2.5-VL cc594898。八组统一排除视频包损坏的 sample_332 及其 5 题。[ccc0cb7c13](../exp/027-streamingbench/results/streamingbench-rt-excl332-fps0.5-ccc0cb7c13.json) · [CSV](../exp/027-streamingbench/results/streamingbench-rt-excl332-fps0.5-ccc0cb7c13.csv) |
