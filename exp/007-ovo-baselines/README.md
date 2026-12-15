# 007　OVO-Bench 流式视频系统对照

用同一批实时感知与回溯题比较 ReKV、HERMES、MuKV、Ours 和 Ours + Recent-3。五组均使用冻结的 LLaVA-OneVision Qwen2 7B OV、相同的原始视频、时间戳、选项顺序和字母打分。主设置为 **0.5 FPS、FP16、每卡一个进程**。每个系统按自身机制维护记忆，读取量和存储预算有差别。

## 最近三帧对照

[两组实现](ours.py)在 007 的视频预处理与精度设置下运行，均使用种子 42。每批已到达帧按视频起点对齐到四帧窗口，直接调用 [006 E 的 time_time](../006-budget-allocation/policies.py) 与 [001 的窗口记忆](../001-anchor-context/engine.py)。不足四帧时从上一个完整窗口预览选择，后续用保留的特征补齐，不重复编码，也不提前更新 Oldest。写入阶段不调用语言模型。

| 方法 | 共同的稀疏记忆 | 读出时额外保留 |
|---|---|---|
| `ours` | 每窗 32 个时间差异锚点 + 32 个 Oldest 补充位置，最多 64 窗 | 无，最多 4,096 个视觉位置 |
| `ours_recent3` | 与原版相同 | 最近三个采样帧的完整网格，每帧 196 个位置，合并后最多 4,684 个视觉位置 |

“最近”以问题时刻已到达的采样帧为准，可以跨窗口。即使上一窗口没有入选历史抽样，最近三帧仍然完整可读。读出按帧号和网格坐标取并集，保留原始时空顺序。视频开头不足三帧时保留全部已到达位置。第四帧到达后，第一帧只有原选择器选中的位置依然可读。完整缓存不影响后续时间差异或 Oldest。

主比较为 **ours_recent3 减 ours**。逐题检查两组原始稀疏位置的 SHA-256 一致，报告 RT、BT、两类均分差及视频配对 95% 区间。`tokens_per_question` 记录基础、净增加与最终视觉 token 数的均值和最大值。新增位置会增加问后预填充成本，解释准确率时一并报告实际长度和响应延迟。两组的 `compression_s` 与 `kv_s` 都计入投影后选择及缓存维护，含 Recent-3 的额外拷贝。

## 外部系统

以已有流式论文中反复出现的对照、与问题未知场景的相关性、公开实现的完整度为依据。[HERMES 表 1](https://aclanthology.org/2026.acl-long.381.pdf#page=6)和 [STC 表 1](https://arxiv.org/pdf/2512.00891#page=6)都报告了 ReKV。[StreamLoG 表 3](https://arxiv.org/pdf/2611.38573#page=6)在 LLaVA-OV-7B 上同时比较了下面三种方法。三者分别覆盖经典检索、固定预算 KV 压缩和多粒度压缩后检索。后续研究视觉选择器时，可另外考虑 StreamingTOM 的 CTR 和 STC-Pruner。

| 系统 | 公开实现和参数 | 适配点 |
|---|---|---|
| [ReKV · ICLR 2025](https://github.com/Becomebright/ReKV/tree/5a17285d5e1a7488228eb0098b5e586d72a73e3a) | 局部长度 15,000，按层内部检索，最多 64 个单帧块，每帧 196 位置 | 使用作者的 attention、缓存管理与检索代码。在公共 Transformers 版本上从 Qwen2 配置读取 RoPE 参数。保留 CPU 历史，不设独立 token 压缩耗时 |
| [HERMES · ACL 2026](https://github.com/haowei-freesky/HERMES/tree/8d699b16a6bedb9086c1b39ec4253c6a1d1ce789) | kv_size 4,000，代理问题，按层筛选、折叠与位置重排 | 使用作者 LLaVA 实现。把旧 RoPE 表调用转为 4.46.3 的 position_ids 调用，逐层应用逻辑位置。读出后不写入真实问答 |
| [MuKV · CVPR 2026](https://github.com/IMBALDY/MuKV/tree/2127b875ea1c2d91e4349324edbd779168a3da9e) | 按作者 [RVS 主脚本](https://github.com/IMBALDY/MuKV/blob/2127b875ea1c2d91e4349324edbd779168a3da9e/scripts/sh/run_mukv_rvs_ego.sh) 使用 49 / 196 / 784 三种粒度，保留率 0.1 / 0.1 / 0.8，检索 20 / 32 / 12 块，Attention + FFT 与上下文重排 | 改用共同 7B 模型。跨调用保留不满四帧的余量，避免提问截断后丢掉整个粗粒度块 |

均为基于作者代码的统一协议复测，不照抄论文中的实测值。每个进程只载入一个上游项目。见 [源码清单与 SHA-256](upstream.json)、[模型适配](adapters.py)、[固定参数](protocol.py)。HERMES 提供 MIT 许可。另两项以固定版本从作者仓库获取，在本仓库只提交适配与校验代码。

## 服务器首次运行或更新

在服务器容器的 Bash 中执行。示例使用 5、6、7 号卡，请按实际分配更换。模型、数据集、依赖和上游源码共用缓存。首次 OVO 下载需要约 44 GB 源视频分卷，另留解包空间。ReKV 和 MuKV 会在主存保存历史 KV，若内存紧张可减少同时使用的 GPU 数量。

```bash
(
  set -e
  cd /workspace
  if [ ! -d experiment/.git ]; then
    git clone git@github.com:HelloworldLafeng/video-token.git experiment
  fi
  cd experiment
  git pull --ff-only
  bash scripts/setup-env.sh
  source /opt/conda/etc/profile.d/conda.sh
  conda activate /workspace/conda/envs/video-token
  unset LIMIT_VIDEOS METHODS
  export FPS=0.5 GPU_IDS=5,6,7
  bash exp/007-ovo-baselines/run.sh prepare
  bash exp/007-ovo-baselines/run.sh run
  bash exp/007-ovo-baselines/run.sh submit
)
```

`prepare` 复用 001 的下载脚本，按需补齐模型与 OVO 数据，使用 scripts/hf-endpoint 或外部指定的 HF_ENDPOINT。上游 Python 源码来自 raw.githubusercontent.com，只下载所选外部方法必需的文件。校验失败即停止。公共环境复用 torch 2.4.1、Transformers 4.46.3 等依赖。只有外部方法需要补装 logzero 1.7.0。推理使用本地资产。直接执行 `run` 也会自动准备资源。

### 只运行两组 Ours

服务器已有仓库和公共环境时可直接执行。模型与视频齐备后，两组无需下载外部基线源码。保持同一修订和 FPS，后续五组联跑会复用已有明细。

```bash
(
  set -e
  cd /workspace/experiment
  git pull --ff-only
  unset LIMIT_VIDEOS
  export FPS=0.5 GPU_IDS=5,6,7 METHODS=ours,ours_recent3
  bash exp/007-ovo-baselines/run.sh run
  bash exp/007-ovo-baselines/run.sh submit
)
```

### 单视频检查和分组运行

以下命令相互独立。在服务器完成环境配置后执行。限制视频数的运行只写 assets，不允许提交，首次单视频仍需要全部分卷。

```bash
cd /workspace/experiment
GPU_IDS=5 LIMIT_VIDEOS=1 bash exp/007-ovo-baselines/run.sh
GPU_IDS=5,6,7 METHODS=rekv,hermes bash exp/007-ovo-baselines/run.sh
GPU_IDS=5,6,7 METHODS=mukv bash exp/007-ovo-baselines/run.sh
```

若要按 006 的 2 FPS 运行，启动、检查、汇总和提交均指定 `FPS=2`。默认 0.5，另支持 1。切换 FPS 或限制视频数会改变运行目录。相同配置下各方法的明细可以复用。主结果用 0.5 FPS 是为了衔接 ReKV 和 HERMES 的原生实验设置。跨采样率、不同骨干配置或不同数据集不能直接计算方法加速比。

### 后台、断点与提交

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS METHODS
export FPS=0.5 GPU_IDS=5,6,7
nohup bash exp/007-ovo-baselines/run.sh run >>007.log 2>&1 </dev/null &
echo "PID $!"
tail -30 007.log
bash exp/007-ovo-baselines/run.sh status
```

主运行目录为 `assets/runs/007/ovo-rt-bt-full-fps0.5-代码版本前十位/`。每个方法有独立的 GPU 日志、逐视频 JSON、文件锁及失败堆栈。卡间按视频动态领取，长前缀优先，各方法依次运行。上一轮结束且错误处理后可重跑，既有记录会核对版本和标注。缺失视频、无效选项、PTS 前缀不一致或方法不全均不能提交。若按方法拆开运行，最后取消 METHODS 后执行下列命令。

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS METHODS
export FPS=0.5
bash exp/007-ovo-baselines/run.sh report
bash exp/007-ovo-baselines/run.sh submit
git status --short --branch
```

`report` 只生成汇总，`register` 增加登记，`submit` 会再次核验并只提交两份登记表和本次 results/ 下包含配置的小型 JSON，然后推送。全量 512 视频可以按全部五组、外部三组或 Ours 两组分别登记，汇总文件各自独立。若本地还有其他暂存改动或登记表有无关修改，先单独处理。配置中的 code 取最近影响实验入口、源码清单、依赖或数据准备脚本的 Git 提交。

## 评测与计时

- [官方标注](https://github.com/JoeLeelyf/OVO-Bench/blob/c34093f9a072d93f9e1c6b923446dfba71f4528e/data/ovo_bench_new.json)按源视频分组，512 个视频、1,468 题。RT 在 OCR、ACR、ATR、STU、FPD、OJR 六项上取宏平均，BT 在 EPM、ASI、HLD 三项上取宏平均。主指标 RT_BT = (RT + BT) / 2。另列逐题均值。未评测主动响应，不称完整 OVO Overall。
- 采用官方 gt 索引。包括有重复选项的第 1303 题以及 13 道五选一问题。生成选项字母前，只在该题的合法字母 logits 上取最大值。ReKV、MuKV 只将题干用于检索，读出时使用相同的题干、选项和提示语。HERMES 用代理问题压缩，不将前一题写入历史。
- 每种方法各自顺序解码同一视频一次，按时间戳采样。持续流每 16 个采样帧写入，问题落在中途先写入已到达部分，同时间问题共享可见帧。HERMES 在未满块上临时执行压缩供读出，下一次写入沿用未截断的历史。每题保存帧数、最后时间戳、时间戳序列摘要，生成对比表时逐题核对。
- 单方法预热后计时，使用 CUDA 同步的墙钟时间。**compression_ms_per_frame** 按实际采样帧数归一化。HERMES 包含代理评分和 KV 管理，MuKV 统计多粒度写入中扣除 LLM 前向后的时间，包括筛选、索引及向 CPU 保存，ReKV 为 null。不同实现的压缩范围有差异。
- **kv_stage_ms_per_frame** 从得到投影和池化结果算到写入完成，包含语言模型预填充、压缩与缓存维护，可与压缩分项对照。**write_fps** 含前缀初始化、预处理、视觉编码、投影和 KV 阶段，不含解码和问答。压缩耗时嵌套在写入耗时中。
- **relative_times** 按相同前缀的累计耗时计算基准耗时除以本方法耗时。压缩分项以 HERMES 为基准，投影后写入与端到端以 ReKV 为基准。Recent-3 另列相对原版 Ours 的压缩及端到端耗时比。未测量、无对应步骤或使用不同型号 GPU 时为 null。同步计时有额外开销，尤其 MuKV 逐块同步，分项比值仅用于诊断。各自保留的 token 数和表征形式不同。
- **option_ms_p50 / p95** 为按题计的首个选项决策时间，包含未满块刷新、检索和字母打分。**seconds_per_video_minute** 覆盖解码至最后一题，分母按各视频最后提问时间求和。分项存在重合，不能相加。计时不含模型加载、预热、等待视频实时播放或写 JSON。多卡累计用时与总墙钟时间区分。需要独立速度数字时，统一使用同型号空闲单卡，并检查 GPU 日志。
- 以 ReKV 为参照，报告 RT、BT、两类均值的配对差及 95% 区间。按类别分别整视频重采样 2,000 次，同一次抽样复用各方法的索引，按任务重算宏平均。区间未做多重校正。
- 本地合成检查用 `python -m unittest discover -s exp/007-ovo-baselines -v`。真实推理、性能测量和结果登记在服务器完成。
