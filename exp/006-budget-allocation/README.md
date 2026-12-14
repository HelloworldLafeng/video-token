# 实验 006｜如何给流式视频的各帧分配 token？

在 005 中，时间差异只决定帧内位置，逐帧名额仍依赖原始 KeyDiff。006 检验把时间差异直接用于窗口内全局排序，能否兼顾问答准确率与计算效率。主评测比较五组准确率和选择成本，独立测速可单独执行。

## 在服务器启动

在服务器容器的 Bash 中执行。已有仓库快进更新，首次克隆沿用已配置的 GitHub SSH 路由。公共环境和资产沿用 001–005，缺失时自动调用 001 的 download.sh 和现有缓存，默认使用 scripts/hf-endpoint，显式 HF_ENDPOINT 优先。推理阶段离线。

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
  unset LIMIT_VIDEOS PROFILE_VIDEOS
  GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 PRIMARY_COPIES=2 \
    nohup bash exp/006-budget-allocation/run.sh >006.log 2>&1 </dev/null &
  echo "PID $!"
)
```

### 多卡调度

- 5、6、7 是主卡。启动时有至少 52 GiB 空闲且 PRIMARY_COPIES=2 时，每张尝试第二个独立进程，以重叠解码、CPU 调度和推理。每个进程顺序执行单题推理，不改变输入与 batch。双进程不保证加速，可设 PRIMARY_COPIES=1。
- 0–4 是辅助卡。仅使用容器可见的卡。间隔两秒读取两次 nvidia-smi，要求两次空闲显存至少 21 GiB、GPU 利用率不超过 25%，并在模型加载前复查。不可查询时只尝试主卡。EXTRA_GPU_IDS="" 可关闭辅助卡。
- 001 的 PyTorch 峰值分配为 15.61 GiB，不含完整 CUDA 上下文。加载权重串行化以降低主机内存峰值。CUDA 初始化后再次要求至少 20 GiB 空闲。辅助卡的 PyTorch 分配器上限 18 GiB，主卡每进程最多 22 GiB。该限制只约束本进程分配器，无法保证同卡其他任务不会突然增加显存占用。
- 额外进程在视频开始及每 16 个完整窗口检查余量，低于 2 GiB 时退出。显存不足会终止相应工作进程，未写完的视频不计为完成。长视频优先，文件锁动态领取。所有进程退出后仍有缺失，主卡单进程模式再补一轮。仍缺结果时不汇总。

### 进度与续跑

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
tail -40 006.log
bash exp/006-budget-allocation/run.sh status
```

启动日志记录调度决定和各进程路径，status 列出已完成总数、失败数和每个进程已写入的视频数。运行目录在 assets/runs/006/streamingbench-excl332-版本前十位/，其中 gpu-5.log 和 gpu-5-2.log 代表 5 号卡的两个进程。单个视频异常记录在 sample_编号.error。上一轮结束并排查后，若要仅用主卡稳妥续跑：

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
GPU_IDS=5,6,7 EXTRA_GPU_IDS="" PRIMARY_COPIES=1 \
  nohup bash exp/006-budget-allocation/run.sh >>006.log 2>&1 </dev/null &
echo "PID $!"
```

同版本、同参数自动复用已完成视频。单视频冒烟可用 `GPU_IDS=5 EXTRA_GPU_IDS="" LIMIT_VIDEOS=1 bash exp/006-budget-allocation/run.sh`，限制模式与主结果分离，禁止提交。

### 独立计时与结果提交

主评测 499/499 后自动核验并汇总。需要实测端到端加速时，在空闲的单卡上单独执行以下可选命令。不要与其他工作进程争用该卡。

```bash
cd /workspace/experiment
GPU_IDS=5 LIMIT_VIDEOS=5 bash exp/006-budget-allocation/run.sh profile
```

每种方法单独处理同一批视频，固定种子 42，预热后按视频轮换方法顺序。独立计时覆盖解码至作答、排除模型加载，报告答题时间、每视频分钟工作时间和峰值 CUDA allocated。明细在 assets/runs/006/profile-streamingbench-first-5-版本前十位/profile.json。小样本测速只作诊断。

确认主日志出现“汇总已保存”、两份登记文档没有无关编辑后，在仓库根目录提交。下面的 PROFILE_VIDEOS=5 表示若本次有五视频测速则把摘要并入主 JSON，没有测速也可正常提交。

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
PROFILE_VIDEOS=5 bash exp/006-budget-allocation/run.sh submit
git status --short --branch
```

submit 重新验证配置、15 组逐题预测及名额直方图，更新 doc/experiments.md、doc/assets.md，仅提交这两张登记表和 exp/006-budget-allocation/results/streamingbench-excl332-版本前十位.json，随后推送 origin HEAD。report 只生成汇总，register 只生成汇总及登记。代码版本取最近影响运行代码和环境的 Git 提交。

## 方法与实验协议

| 组 | 逐帧预算来源 | 帧内锚点评分 | 独立选择时需要 LLM 预填充 |
|---|---|---|---|
| A · key_key | KeyDiff 全局排序 | KeyDiff | 是 |
| B · key_time | KeyDiff 全局排序 | 时间差异 | 是 |
| C · uniform_key | 均匀 | KeyDiff | 是 |
| D · uniform_time | 均匀 | 时间差异 | 否 |
| E · time_time | 时间差异全局排序 | 时间差异 | 否 |

所有组使用冻结的 LLaVA-OneVision Qwen2 7B，StreamingBench 499 个有效视频、2,495 题，排除 001 中解码异常的 sample_332。采样 2 FPS，窗口最多四帧，每帧 14×14 个位置。每窗保留 32 个锚点和 32 个 Oldest 补充 token，答题最多读 64 个窗口，种子 42、43、44。

1. **全局排序**在当前窗口已到达的全部位置中按原始分数竞争。第 1–32 名按帧计数作为锚点名额，第 33–64 名按帧计数作为补充名额。E 直接用跨帧可比较的余弦距离，不做帧内百分位变换。E 的锚点就是全局时间差异前 32 名，后 32 个位置按 Oldest 选择。允许某帧名额为零。并列时按时间和网格原序。
2. **均匀分配**在各帧循环分配 64 个名额，前后两半分别对应两类名额。完整窗口每帧 8+8。三帧临时窗口为 [11,11,10] 和 [11,10,11]。一帧或两帧时均分。
3. **时间差异**采用池化后、投影前的 SigLIP 单位特征，比较同位置与上一采样帧的余弦距离，跨窗口延续。视频首帧缺少前驱，B、D、E 统一改为与该帧单位特征平均方向的余弦距离。B 与 005 的时间组首帧初始化不同，应使用本次组内配对结果。
4. **KeyDiff 与 Oldest**沿用 005 的原始差分和 002 的选择历史。各组先排除本帧锚点，优先补充从未入选或最久未选的位置，按该组实际入选的两类位置更新时间戳。问题中途到达时仅预览当前可见前缀，只有完整窗口提交历史。

## 指标解读

主比较 E−D 控制锚点评分、检验时间动态预算与均匀预算的差异。E−B 比较时间与 KeyDiff 分配。E−A 检验完整替代。另报 C−A、D−B、B−A、D−C。按题平均种子命中，再按视频整簇重采样 2,000 次。报告差值的 95% 区间及三项主比较的 Bonferroni 校正区间（各约 98.33%）。区间跨零不能单独证明等效。

- 完整窗口分别记录每类预算及总预算的逐帧计数直方图、四个帧序号的平均名额、标准差与零名额帧占比。保留每 16 帧补充位置覆盖度。
- 主评测共享模型与前向计算，统计每次窗口调用的 KeyDiff 预填充和差分、视觉时间评分、预算分配、锚点排序、Oldest 选择成本。各方法只计所依赖的分项，含临时窗口。D/E 独立执行时不会调用选 token 所用的语言模型预填充，回答阶段所有组照常使用语言模型。
- 多进程同卡可能引入等待时间。主汇总的累计进程工作时间不能解释为墙钟时间或单策略速度。主日志另报本轮调度至最后进程退出的墙钟秒数。独立计时不依赖主评测结果。
- 合成检查用 `python exp/006-budget-allocation/test_protocol.py -v`。真实模型与性能测量只在服务器执行。
