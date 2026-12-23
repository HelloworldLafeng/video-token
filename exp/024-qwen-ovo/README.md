# 024　Qwen2.5-VL-7B 上的 OVO-Bench 三方法复测

目标是检验在 Qwen2.5-VL-7B-Instruct 上，VASTER 与 HERMES、FluxMem 对同一视频流的问答表现和推理成本。重点看 FluxMem 在其原生多模态骨干和双帧视觉输入上的表现。模型与方法均不训练。仅评测原 OVO-Bench 实时感知和历史回溯，沿用 [014](../014-auto8/README.md) 的题目、采样、时间线、读出打分和成本口径。当前状态见[实验登记](../../doc/experiments.md)。

## 启动

首次或后续运行通用。按实际授权设置显卡。只准使用 5、6、7 号卡时，设置 `EXTRA_GPU_IDS=`。服务器在仓库内自动复用公共环境、模型和数据，按需下载缺失资产。仅需要 OVO-Bench 和新骨干，无需 StreamingBench、MLVU 或 OneVision 权重。

```bash
(
  set -e
  cd /workspace
  if [ ! -d experiment/.git ]; then
    git clone git@github.com:HelloworldLafeng/video-token.git experiment
  fi
  cd experiment
  git pull --ff-only
  export GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 MAX_GPUS=4
  export VERIFY_WORKERS=8
  bash exp/024-qwen-ovo/start.sh
)
```

启动命令返回后台 PID。从环境配置到资产核验、逐视频兼容性检查、全量复测、登记、提交、推送均由后台执行。若只想进行兼容性检查，使用 `bash exp/024-qwen-ovo/start.sh pilot`，不提交正式结果。检查和全量分开保存，后者重新测量全部视频。

```bash
cd /workspace/experiment
bash exp/024-qwen-ovo/run.sh status
tail -n 45 -f 024.log
```

Ctrl+C 只退出日志跟踪。下载时可用 `du -sh assets/models/Qwen2.5-VL-7B-Instruct` 查看缓存大小。首次没有 OVO 标注时，先查看日志，准备好标注后再查进度。完成推送的标记是 `024 submitted`。逐卡日志、错误和断点在 `assets/runs/024/ovo-rt-bt-qwen25-fps0.5-<代码前十位>/`，检查阶段在其 `pilot/` 子目录。运行时请保持登记表与暂存区干净。恢复时同一版本重复上面的命令，保留模型分片、输入校验和已有断点。只有提交失败且全部计算完成时可单独执行 `bash exp/024-qwen-ovo/run.sh submit`。另有 `prepare`、`pilot`、`run`、`report` 和 `run-submit` 分步入口。

## 输入、取样与可比性

- 锁定 [Qwen 权重](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)和[文件摘要](sources.json)。五个权重分片约 15.45 GiB。使用项目的 HF 镜像，显式 `HF_ENDPOINT` 优先。权重公开，无需传入 023 的令牌。保留已校验的分片和可续传的 .part，逐文件检查空间，预留 10 GiB。HERMES 和 FluxMem 源码按提交号获取，逐文件核对 SHA-256。
- 复用 `video-token` 环境的 PyTorch 2.4.1、PyAV 13.1.0、Pillow 10.4.0。024 的 Transformers 4.57.1 等版本按 [requirements.txt](requirements.txt) 隔离在 `assets/runs/024/deps-*/`，不替换 014 的 Transformers。问答均用同一 Qwen 系统消息和视频模板、FP16、SDPA，对原候选字母的首步分数取最大值。Qwen 的时空位置编码给出网格边界，不沿用 OneVision 的帧间文本换行。
- 再用 014 的解码记录核验全部 512 段视频、71,688 个采样帧与 1,468 个原始提问前缀。若缺少记录，在 024 目录内重新进行 CPU 双解码校验，比对原摘要。各方法独立读取视频。每秒采样 0.5 帧，最多 16 个采样帧写入一批，提问时立刻刷新已到达的不足一批的帧。
- 三组统一双三次缩放至 392×392 像素，Qwen 原生时间块为两个相邻采样帧，每个时间网格经 2×2 空间合并后为 14×14，即 196 个视觉位置。每对间隔 4 秒，对应 M-RoPE 时间坐标步长 8。启动时对照模型的 `get_rope_index` 核验坐标。保留真实帧数和时间戳。奇数前缀只用已到达的末帧临时补成一对，后续以真实帧对重算，预览不会永久推进历史。同一可见前缀重复提问不重复写入。
- 014 中 256 段视频最后一次提问时的帧数为奇数。最终 35,972 个时间网格，共 7,050,512 个视觉位置。报告中的 `final_prefix_grid_tokens` 是最终前缀原始网格总量，`projected_tokens` 另计中途产生的预览开销。没有把 014 的单帧网格数套用到 Qwen。跨骨干时不仅权重有变化，网格时间粒度、近期覆盖、读出格式与依赖版本也不同。速度只在 024 同轮内比较。

## 三种方法

1. **FluxMem** 直接调用作者 [FluxMem.process_memory_streaming](https://github.com/ShareLab-SII/FluxMem/blob/6fdbf65b6f2af1a94ca41d542be5be86a565d338/models/qwen2-5-vl/src/qwen2_5_vl_fluxmem/fluxmem.py)，复用 [011 锁定的两个原始文件](../011-fluxmem/upstream.json)。按[作者 OVO 设置](https://github.com/ShareLab-SII/FluxMem/blob/6fdbf65b6f2af1a94ca41d542be5be86a565d338/evaluation/ovobench/ovobench.sh)取短期 8 帧、中期 64 帧，在原生双帧路径对应 4 和 32 个网格。原始投影向量增量留在显存，每次提问用当前可见前缀的新副本调用原始预填充记忆函数，保留选出的三维位置和合并后的向量。真实问题不更新记忆。每次的剪枝与合并计入读出，`memory_inside_read_ms` 是其子项，不能重复相加。014 的 OneVision 版在写入阶段增量维护，这是两轮间的重要差异。这里复用了作者的原生记忆算法，未照搬其按题截取视频、1 FPS、最多 256 帧及自由生成的整套评测，成绩不直接对齐原文 OVO Overall。
2. **HERMES** 使用[作者 Qwen 代码](https://github.com/haowei-freesky/HERMES/blob/8d699b16a6bedb9086c1b39ec4253c6a1d1ce789/inference/qwenvl_hermes.py)的代理查询、分层保留、三维位置处理和摘要合并，预算 4,000。共享前端提供新时间网格。以真实网格索引生成位置，读出按各层压缩后的逻辑位置设置旋转编码。完整帧对的 KV 延续到下批。只有到达 16 帧边界才提交压缩后的缓存，中途提问只压缩临时视图。每题单独建立读出缓存，保障下一次写入不会包含历史问答。记录的视觉位置数表示每层保留的视觉 KV 槽位，包含摘要槽位。
3. **VASTER** 在合并前视觉特征上按 2×2 取均值、还原窗口重排并归一化，按相邻网格同坐标的余弦差异评分。复用 006 的逐网格名额与时间戳轮换，每四个真实采样帧对应两个网格，共 32 Anchor + 32 Sweep。未满窗在副本上预览。001 的固定哈希抽样最多保留 64 窗。近期保留覆盖最近三个采样帧的最少完整网格并去重。至少三帧时，奇数前缀覆盖三帧，偶数前缀覆盖四帧，开头不足三帧时全留。保存的是 Qwen 合并后的视觉向量，读出时恢复原网格坐标。

**范围。** [ReKV](https://github.com/Becomebright/ReKV/tree/5a17285d5e1a7488228eb0098b5e586d72a73e3a) 与 [MuKV](https://github.com/IMBALDY/MuKV/tree/2127b875ea1c2d91e4349324edbd779168a3da9e) 在所检查的官方版本里未找到适用于 Qwen2.5-VL-7B 的现成流式评测入口。024 不引入未经核验的额外移植，014 的五组结果保持原样。

## 核验与结果

每组预热相同的合成帧，检查重复读取与末帧替换。兼容性检查取 014 名单中 402、140、135、163、157、348、85、0、366 号视频（从零计数），共 1,570 帧、47 题，包含单帧、重复问答、完整批、超过历史上限的视频。检查失败即保留日志和断点，不提交不完整结果。全量阶段依次运行 FluxMem、HERMES、VASTER，保留 014 的显卡准入、128 段视频设备复核子集与逐视频暂停恢复机制。

回答时间计入提问触发的刷新。累计服务时间覆盖解码、采样、转图、视觉编码、写入与选项决策，刷新只计一次。按 014 对六项实时感知与三项历史回溯分别宏平均，再对两类等权平均。每次汇总检查原始前缀、投影数量、提示长度、预算与三组题目配对。只提交本目录 `results/` 下的全量 JSON、CSV 与两张登记表。JSON 包含配置、逐题预测、选项分数、读出量、分项耗时、设备与视频级统计。CSV 为三行主表。合成测试入口为 `python -B -m unittest discover -s exp/024-qwen-ovo -v`。
