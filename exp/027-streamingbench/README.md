# 027　StreamingBench 实时视觉理解复测

在同一批原始视频上重测论文表 1 的八行。比较同一骨干下的实时问答准确率、每次提问的响应延迟、每分钟视频的处理时间和峰值显存。保留表 1 的配置，不用 StreamingBench 重新调参。早期选择器研究用过这一基准，论文将其作为第二个基准的系统比较，避免声称测试数据从未参与方法开发。

| 骨干 | 方法 | 实现 |
|---|---|---|
| LLaVA-OneVision (Qwen2-7B) | ReKV、HERMES、MuKV、FluxMem 移植版、VASTER | [014](../014-auto8/README.md) 的五个独立后端。VASTER 使用帧间换行 |
| Qwen2.5-VL-7B-Instruct | HERMES、FluxMem | [024](../024-qwen-ovo/README.md) 的原生双帧实现 |
| Qwen2.5-VL-7B-Instruct | VASTER | [026](../026-qwen-single/README.md) 的逐帧增量实现，保留原始时空坐标 |

### 2026-12-23　有效集与恢复

首次运行 `f9438bc365` 已下载 301–350 分卷，在预检时停止，八组均未开始推理。sample_332 的索引可读至 607.94 秒，连续解码的最后一帧 PTS 为 246.3461 秒。分别定位到 250、265、330、410、500、590 秒，六组各 90 个视频包的内容均全零，均未解出画面。该视频的五道原题在 13、175、180、329、500 秒，末两题缺失对应时段。

- 传入 `--exclude-332`，按 [002 的记录](../002-position-history/README.md)和 016、017 已使用的固定有效集，八行统一评测 499 段、2,495 题。保留原文件，整段排除 sample_332，避免挑选同一视频中的问题。属性感知 309 题、事件理解 157 题，其他八项题量不变。不得还有其他缺失。配置记录排除原因、题号、任务与时间戳，CSV 明示范围与视频数。论文报告时注明这一限制。
- 不加该参数仍要求全部 500 段、2,500 题。下载与解码核验分开，`prepare` 可以独立补齐所有文件。完整评测在下载后先单独核验 sample_332，未通过即停止，不自动切换口径。两套断点、汇总文件分开。
- 首次已恢复的分卷不用重下。使用有效集时，首次状态为 49/499，另外 450 段按缺失清单继续下载。原 `f9438bc365` 目录下的错误日志不影响新目录。

### 服务器空间

027 不访问 MLVU 或 OVO-Bench 视频。023 的 A、B 批逐题结果、稀疏位置、汇总 JSON 和 CSV 均已归档，复核论文表 4 不依赖视频。如要重新做推理或从原片截取案例，则需要相应视频。仅在决定回收 B 批且该批没有任务读取时，独立执行下列命令。脚本检查归档、远端提交、创建记录和文件哈希，保留标注、旧文件、检查点和结果。已释放可跳过，遇到报错保留现场。

```bash
(
  set -e
  cd /workspace/experiment
  git pull --ff-only
  bash exp/023-mlvu/run.sh release-b
  df -h /workspace
)
```

[官方 Real-Time 源](https://huggingface.co/datasets/mjuicem/StreamingBench/tree/48872fa707124474ce4c5172ddc58efb8bc88058)使用十个分卷，共约 122.53 GiB，最大约 17.55 GiB。复用旧的 `assets/datasets/streamingbench/`。按缺失的 MP4 决定取哪些包，先取 301–350，再逐包下载、校验 SHA-256、按白名单解压并释放 027 自己的临时 ZIP。保留所有视频。缺少整套视频且模型已在时，按约 190 GiB 空闲规划，实际以每次写入前的剩余空间为准。默认另留 40 GiB，变量 `SB_RESERVE_GIB` 可调整。仅恢复公开数据，无需输入 HF 令牌。默认走 `scripts/hf-endpoint`，显式设置 `HF_ENDPOINT` 优先。

### 首次与后续运行

以下命令启动后台作业。只使用获准的卡。只允许 5–7 时把 `EXTRA_GPU_IDS` 设为空串。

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
  bash exp/027-streamingbench/start.sh --exclude-332
)
```

`start.sh` 默认执行 `run-submit`，复用公共 video-token 环境，激活后准备缺少的模型和数据，校验视频、调度八组、生成汇总、登记并推送结果。两套 Transformers 由独立进程加载。只想准备资产可用 `start.sh prepare --exclude-332`，加 CPU 输入检查用 `start.sh verify --exclude-332`，测完只保存本地结果用 `start.sh run --exclude-332`。使用原始启动命令可在同版代码下恢复，不重复运行已完成且通过核验的逐视频结果。

```bash
cd /workspace/experiment
bash exp/027-streamingbench/run.sh status --exclude-332
tail -n 40 -f 027.log
```

退出 tail 只停止跟踪日志。状态页显示主进程是否在运行、分卷下载进度、视频数、输入核验数、各行已完成视频数和首个报错位置。每卡日志与断点保存在 `assets/runs/027/streamingbench-rt-excl332-fps0.5-<代码前十位>/`。校验与推理均不缓存整批 RGB。每卡一个进程，分方法执行，最多同时占用 MAX_GPUS 张通过检查的 A100。显存压力退出、磁盘不足或网络中断时保留断点。报错后先查看对应 .error 或 GPU 日志。已完成推理时，`bash exp/027-streamingbench/run.sh report --exclude-332` 复核并汇总，`bash exp/027-streamingbench/run.sh submit --exclude-332` 额外提交推送。直至看到 `027 submitted` 且远端提交一致再视为完成。

### 评测约定

- 使用 [Real_Time_Visual_Understanding.csv](https://huggingface.co/datasets/mjuicem/StreamingBench/blob/48872fa707124474ce4c5172ddc58efb8bc88058/StreamingBench/Real_Time_Visual_Understanding.csv)。原始标注覆盖 500 个视频，每段 5 题，十项合计 2,500 题。核验 CSV 摘要、题号、选项标签、任务题量。51 段的 CSV 行序与提问时间先后不一致，按原时间戳稳定回放。18 段有同刻问题，保持同刻原题序。保留全部 ID、选项顺序和提问时刻。选项自带的 A. 至 D. 只渲染一次。仅把当前题目和选项交给后端，依据首步候选字母分数作答。
- 固定 FP16、0.5 FPS、16 帧写入批次和种子 42，按各法原记忆预算执行。VASTER 每四个真实采样帧保留 32 个 Anchor 和 32 个 Sweep 位置，最多 64 窗，最近三帧完整保留、读出时去重。Qwen 输入 392×392，HERMES 和 FluxMem 每两帧合成一个网格，奇数末帧临时预览。VASTER 独立编码各帧。标注可见范围相同，编码工作量不同。
- 采用原始显示时间，取每个采样时刻后首个可见帧，题目在原时刻刷新。预检在计时外完成，普通视频比较默认解码和 AUTO-8 的采样时间、尺寸、RGB 与逐题前缀。仅全量模式涉及 sample_332。旧实验中 sample_332 的 H.264 码流曾在解码中途报错。该视频先用两次独立的 PyAV AUTO-8 逐包解码核验，仅在遇到 InvalidDataError 时越过异常包，保留后续原始 PTS，记录包号、损坏帧数、最大间隔及最后时刻。不能恢复到末题附近、两次结果不一致或任何题没有合法前缀都会停止。八行使用完全相同的处理规则和前缀核对，预览不读未来帧，不以旧的 499 段结果代替全量数据。写论文时按日志披露异常处理。
- 主分为答对题数除以所评题数（有效集 2,495，全量 2,500），与 [FluxMem 计分方式](https://github.com/ShareLab-SII/FluxMem/blob/6fdbf65b6f2af1a94ca41d542be5be86a565d338/evaluation/streamingbench/score.py)的 overall 一致。另存十个任务的题量、正确数、准确率及等权均值。与论文中 StreamingBench 选择器观察的 2 FPS、499 段、三种子等设置分开。与 [FluxMem 公开脚本](https://github.com/ShareLab-SII/FluxMem/blob/6fdbf65b6f2af1a94ca41d542be5be86a565d338/evaluation/streamingbench/streamingbench.sh)的 1 FPS、帧数上限等也有差异，本实验按相同条件复测的八行进行比较。
- 每种方法从原始视频独立回放到末题，有效集共 3,992 个视频作业和 19,960 次作答，全量共 4,000 个视频作业和 20,000 次作答。计时边界与 014 相同。响应包含刷新与读出，端到端中刷新只在写入计一次。分母为末题时间之和，有效集约 4,191.57 分钟，全量 4,199.9 分钟。逐题记录均值、P50、P95 的原始延迟数据，写入和端到端按每分钟视频计，峰值取单卡已分配显存最大值。保存共享负载和固定 128 段子集的统计。子集由种子和视频名预选，各行均从同一次全量回放取数。

### 结果与自检

仅在八行齐备后生成 `results/streamingbench-rt-excl332-fps0.5-<代码前十位>.csv` 和同名 JSON（全量模式文件名去掉 `excl332-`）。JSON 保留逐题预测、前缀、耗时、设备与逐视频统计，原视频和检查点不提交。同步更新两份登记表。离线合成检查用 `python -B -m unittest discover -s exp/027-streamingbench -v`。
