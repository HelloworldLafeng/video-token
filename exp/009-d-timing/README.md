# 009　Recent-3 D 独立测速

只加载 008 的 D 组，使用相同系统消息、相同的 Recent-3 视觉记忆，去掉视觉结束向量。每道题只做一次答题前向，不计算 A、B、C，不加载外部方法。模型加载和合成预热不计时。目标是取得 D 单独运行时的准确率、分阶段耗时及显存，复用 007 的历史对照填表。

## 服务器启动

在服务器 Bash 中执行。示例允许调度 0–7 号卡，5、6、7 号优先。仅在已分配给当前作业的设备范围内设置两个列表。模型和数据沿用前几轮已准备的资产。录入结果前请确保两张登记表没有无关编辑。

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
  unset LIMIT_VIDEOS
  export GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4
  nohup bash -ec '
    bash exp/009-d-timing/run.sh run
    bash exp/009-d-timing/run.sh submit
  ' >>009.log 2>&1 </dev/null &
  echo "PID $!"
)
```

已配置公共环境的服务器可省略首次配置脚本。入口自动激活 video-token。只在缺少模型、标注或视频时调用 001 下载入口，默认 HF-Mirror，显式 HF_ENDPOINT 优先。推理只读本地资产。可选命令如下，均在 /workspace/experiment 执行。

```bash
# 只看当前候选卡，无需加载模型
bash exp/009-d-timing/run.sh devices
# 只准备资产及配置
bash exp/009-d-timing/run.sh prepare
# 可选单视频检查，不会提交
GPU_IDS=5 EXTRA_GPU_IDS="" LIMIT_VIDEOS=1 bash exp/009-d-timing/run.sh run
# 进度及日志
tail -30 009.log
bash exp/009-d-timing/run.sh status
```

### 断点与结果

每卡独立一个进程，分配和失败恢复以完整视频为单位。配置、逐题明细、卡号、可用显存快照、各卡日志和失败记录在 `assets/runs/009/ovo-rt-bt-full-fps0.5-D-版本前十位/`。相同修订、相同范围可以续跑并更改 GPU 列表。仅已有完整集时直接重建汇总。限制模式与全量分目录，限制模式不允许提交。

启动命令已包括提交。若上次失败，先查看 `gpu-编号.log` 及 `ours_recent3/*.error`，待进程退出后可只用 5–7 号卡补齐。若只需补交，跳过 run。report 不做推理，register 生成汇总并登记，submit 复查并只提交两张登记表和本次 results/ 下的 JSON 与 CSV。

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
GPU_IDS=5,6,7 EXTRA_GPU_IDS="" bash exp/009-d-timing/run.sh run
bash exp/009-d-timing/run.sh submit
git status --short --branch
```

## GPU 选择与测速范围

- `GPU_IDS` 默认 5,6,7。`EXTRA_GPU_IDS` 默认 0,1,2,3,4，设为空字符串可禁用辅助卡。使用 nvidia-smi 物理编号，遵守继承的 CUDA_VISIBLE_DEVICES 和 NVIDIA_VISIBLE_DEVICES，每张卡以 UUID 绑定一个进程。不会终止其他用户的任务。
- 每次启动间隔两秒取两次快照。可见 A100 的两个快照均需至少 21 GiB 空闲且利用率不超过 25%。两次已用显存均不超过 1 GiB 且利用率不超过 10% 时归为空闲候选，其余达标设备为共享候选。007、008 已测峰值约 15.92 GiB CUDA allocated，另有分配器预留和 CUDA 上下文开销，因此仅余 15 GiB 的卡不启动。
- 各进程串行加载模型。等待后复查设备、余量与主机内存。CUDA 初始化后至少余 19 GiB，分配器上限取当前空闲减 2 GiB 和卡类别上限中较小者，空闲卡上限 22 GiB，共享卡上限 19 GiB。该上限不约束其他进程。视频开始、每八次写入、结束时检查余量。低于 2 GiB 或遇到显存不足时退出该进程，未提交的视频可由其他卡领取。若还有缺失，再探测并优先用空闲卡补一轮。
- **全量和固定子集**。按 RT 与 BT 分层，层内按最后提问时间从短到长排序，从第 2 项起每四个视频取一个，得到 128 个视频、358 题。存在空闲候选时，优先让它们跑固定子集，其他卡同时跑其余样本。若全部设备都在共享，仍可完成全量并如实标记。启动时空闲且计时抽查中“总占用减本进程预留”不超过 2 GiB 的记录归为 idle，其余标 shared。该指标包含 CUDA 上下文，无法证明全程没有其他负载。
- **读表**。全量结果包含共享卡。JSON 的 `subsets.panel`、`subsets.gpu_class_idle`、`subsets.gpu_class_shared` 和逐卡分组便于识别干扰。检查 `panel_all_idle` 后再描述固定子集。若需要全量都在空闲卡上的测量，首次启动前限定卡号并让所选设备保持空闲。续跑会保留已完成记录，改变设备列表不会重测以前的视频。
- 独立测速指每 GPU 一个 D 实例、每题只读出 D。多进程可以共享 CPU、磁盘和主机带宽。即使属于 idle，硬件级独占也需要由服务器资源管理保证。

## 计时口径

复用 [007 回放](../007-ovo-baselines/stream.py) 及 [008 的拼接函数](../008-readout-ablation/readout.py)。固定 0.5 FPS、FP16、种子 42、16 帧写入、原始问题时间表。与 007 一样，最后一个采样帧按真实时间戳截断，CUDA 同步后读墙钟。每条视频只解码一次。批次未满时，先刷新已经到达的帧，再读出答案。此轮未改变提问频率。

| 指标 | 含义 |
|---|---|
| compression_ms_per_frame | 投影和视频池化之后，到时间差异选择、Oldest 更新和 Recent-3 缓存维护完成，按采样帧归一化 |
| kv_stage_ms_per_frame | 投影后记忆写入。D 无额外 LLM 预填充，数值等于上一项，不能相加 |
| write_fps、write_s_per_video_minute | 含预处理、视觉编码、投影及记忆写入，不含视频解码和问答。FPS 为计算吞吐，实际采样仍为 0.5 FPS |
| refresh_ms、read_ms、response_ms | 刷新、刷新后单题读出、两者合计，各报均值及 P50/P95。刷新属于 write_s，只有读出部分应额外相加。首选项决策不同于自由文本生成 |
| seconds_per_video_minute | 从开始处理到最后一题的累计进程时间除以所有视频前缀分钟之和，排除预热、模型加载、等待视频实时播放和写文件 |
| seconds_per_minute | 各自互斥的分项。PyAV 打开、解码与采样，预处理与视觉主干及初始化，压缩和缓存维护，刷新后读出，转图及其他剩余时间 |
| peak_allocated_bytes、peak_reserved_bytes | 单进程 CUDA allocated 和 reserved 的跨视频最大值，均不包含完整的主存和驱动开销 |

`launch-进程号.json` 在服务器单独记录本次调度的快照、退出码及实际墙钟秒数。主表中累计进程耗时除以视频时长衡量处理成本，不能拿并发结束时间计算单卡加速。

## 可核验结果

- 完成后 `results/*.csv` 为 007 历史方法与 009 D 的对照表，包含 RT、BT、两类均分、HLD、各阶段耗时、峰值显存、准确率差和耗时比。标签 007 的行全部来自已提交旧结果。加速比按历史方法耗时除以本次 D 耗时计算，显卡型号或输入总数不匹配时留空。ReKV 无独立压缩分项。
- `results/*.json` 含配置、实测 D 准确率、各组时间、逐视频紧凑数据及每题响应毫秒数。按 `video_columns` 解析 `video_rows`，第 i 行对应配置中的第 i 个视频。单组时间的 95% 区间按视频有放回抽样 2,000 次重算总量比，描述抽样波动。
- `reference_008` 核验 008 D 的汇总、采样帧总数及已提交 HLD 预测。若有服务器明细，再核对逐题前缀、视觉位置、token 数和预测差异。出现变化时保留本次实测值并打印警告。
- `historical_speedups` 只读 007 基线。明细齐全并核对通过时，对相同视频做配对重采样，报告全量和固定子集的时间比区间、按 RT/BT 分层的准确率差区间。若缺失旧明细，保留汇总可核对的点估计，绝不重跑旧模型。跨轮对比不能消除 GPU 竞争、磁盘缓存和运行顺序的影响，不能视作同卡随机轮换实验。
- 本地合成测试用 `python -m unittest discover -s exp/009-d-timing -v`。真实推理和性能测量在服务器完成。
