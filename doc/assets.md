# 服务器资产登记

路径相对于服务器的仓库根目录。首次克隆后可执行 `mkdir -p assets/models assets/datasets` 创建目录。多个实验共用这些位置，Git 忽略整个 `assets/`。

当前没有已登记为下载完成的资产。下表是首轮实验的计划位置，服务器上的实际目录和版本在准备资产后更新。

| 资产 | 用途 | 来源 | 计划位置 | 状态与版本 |
|---|---|---|---|---|
| LLaVA-OneVision Qwen2 7B OV | 主模型 | [模型卡](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf) | `assets/models/llava-onevision-qwen2-7b-ov-hf/` | 待配置，下载时记录 revision |
| StreamingBench | 主评测，Real-Time Visual Understanding 子集 | [官方项目](https://streamingbench.github.io/) | `assets/datasets/streamingbench/` | 待配置，下载时记录标注版本及视频范围 |
| OVO-Bench | 独立验证，Real-Time Visual Perception 和 Backward Tracing 子集 | [官方项目](https://joeleelyf.github.io/OVO-Bench/) | `assets/datasets/ovo-bench/` | 待配置，下载时记录标注版本及视频范围 |
| TAP-Vid | 可选的运动匹配定位诊断 | [官方仓库](https://github.com/google-deepmind/tapnet) | `assets/datasets/tap-vid/` | 按需准备，届时记录使用的子集和版本 |
