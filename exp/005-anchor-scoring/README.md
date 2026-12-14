# 实验 005｜固定 Oldest，比较前 32 个视觉 token 的选法

004 固定了锚点，改变了补充位置的排序。005 固定补充位置的 Oldest 规则，将实验变量移到锚点评分。研究问题是，在每帧两类名额都相同的条件下，哪种评分可以提高问答准确率，收益是否值得额外计算？

## 对照设计

按 2 FPS 采样，至多 4 帧一窗，每帧 14×14 个网格位置。所有方法先用原始 KeyDiff 在当前可见窗口做一次稳定排序，分别统计前 32 名和第 33–64 名落在每帧的数量。第一个数量决定该帧的锚点名额，第二个数量决定该帧的补充名额。每组只在帧内重新选择锚点，同分按行优先原序。若提问落在窗口中间，按已到达部分计算两份名额，仍保留 64 个唯一位置。

| 组 | 前 32 个锚点的帧内评分 | 后 32 个补充位置 |
|---|---|---|
| A · original | 原始 KeyDiff。逐帧沿行优先序列，与前一个 Key 做 L2 差分，首个位置为零 | Oldest |
| B · spatial | 二维空间差异。计算与上、下、左、右有效邻居的 Key 欧氏距离，取平均。角点有两个邻居，边缘不跨行 | Oldest |
| C · temporal | 时间差异。当前与上一采样帧同坐标的视觉特征余弦距离 | Oldest |
| D · joint | 时空联合。分别将 B、C 换算成帧内百分位，两个分数各占 50% | Oldest |
| E · change | KeyDiff 排名变化。原始 KeyDiff 帧内百分位与上一采样帧同坐标百分位之差的绝对值 | Oldest |

- A、B 使用末层旋转后的 Key，先跨 KV 头求平均。C 使用投影前的 SigLIP 特征，做视频池化后归一化。D 与 E 的百分位按升序平均名次计算，并列取中间名次。E 复用 004 的标量变化信号，只对锚点排序。
- C、D、E 在整个视频第一采样帧回退到 A，以后始终比较相邻采样帧，包括跨窗口的首尾帧。提问只读已经到达的帧，临时窗口不写回时间特征、排名或 Oldest 历史。D 的等权是预先设定的选择，未调参。
- **统一 Oldest**：每帧排除本组锚点，从其余位置中选择最久未被保留的位置。未入选过的优先，平局使用与 002 相同的视频、种子和采样帧号生成的随机顺序。每组用实际入选的锚点和补充位置更新时间戳。由于锚点会变，后续候选位置和时间戳可能不同。没有任何视觉分数参与补充位置的排序。
- 沿用 [002 协议](../002-position-history/README.md) 的冻结 LLaVA-OneVision Qwen2 7B、64 窗记忆及问答模板。StreamingBench 有效集 499 个视频、2,495 道题，排除 001 中已确认解码异常的 sample_332。种子 42、43、44，每题共 15 组预测。A 应复现 002 的 Oldest。

## 统计与分析

主比较为 B、C、D、E 各自减 A。每题先平均三个种子的命中，再按视频整簇配对重采样 2,000 次。汇总同时保留逐种子准确率和差值、普通 95% 百分位区间及四项主比较 Bonferroni 校正所用的 98.75% 区间。D−B、D−C、C−B、E−C 用于辅助解释。单视频检查不计算区间。

**替换率**在完整窗口内，按相同种子的帧号及网格坐标，相对 A 分别比较锚点、补充位置及最终集合，分母分别为 32、32、64。某个位置可能从锚点变成补充位置，因而两部分的替换率不能直接相加。另统计每连续 16 个采样帧补充位置覆盖的不同网格坐标数，沿用 002 口径。

**选择开销**按调用次数统计，含临时窗口。分列新增评分、帧内锚点排序和 Oldest 耗时。D 计入 B、C 的评分及融合，C/D 包含额外池化、归一化、时间差分及分数传输。共用视频编码、原始 KeyDiff、名额计算和作答不计入。持久状态按独立运行一个种子计算，含 Oldest 时间戳、C/D 的一帧特征或 E 的一帧排名。端到端速度应另用 profile 测量。

## 服务器运行

以下为 Bash 命令。首次克隆和原仓库更新使用同一入口，三卡动态领取视频，每卡加载一份模型。GPU 5、6、7 按本次分配指定，后续可调整。脚本复用公共环境，检查本地资产，缺失时调用 exp/001-anchor-context/download.sh 续传。默认用 scripts/hf-endpoint，显式 HF_ENDPOINT 优先。推理阶段离线。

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
  GPU_IDS=5,6,7 nohup bash exp/005-anchor-scoring/run.sh >005.log 2>&1 </dev/null &
  echo "PID $!"
)
```

只想先做单视频检查时，在拉取并配置后执行 `GPU_IDS=5 LIMIT_VIDEOS=1 bash exp/005-anchor-scoring/run.sh`。限制模式与主实验分目录保存，不能提交。完整评测可以直接启动。

### 进度、异常和续跑

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
tail -30 005.log
bash exp/005-anchor-scoring/run.sh status
```

主运行目录为 assets/runs/005/streamingbench-excl332-版本前十位/，含完整配置和逐视频记录。status 会显示路径、已写入视频数、剩余数和失败数。各卡日志为该目录下的 gpu-5.log、gpu-6.log、gpu-7.log。单视频异常写入 sample_编号.error，其他视频继续处理。待进程退出、处理完异常原因后执行以下命令，相同版本和参数会跳过已完成视频。

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
GPU_IDS=5,6,7 nohup bash exp/005-anchor-scoring/run.sh >>005.log 2>&1 </dev/null &
echo "PID $!"
```

### 核验和提交

全部写入后自动核验并汇总。可用 `bash exp/005-anchor-scoring/run.sh report` 重建汇总，用 register 只更新登记而不推送。看到 499/499 且日志显示“汇总已保存”，确认两份登记表没有其他待提交编辑后执行：

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
bash exp/005-anchor-scoring/run.sh submit
git status --short --branch
```

submit 复查所有题目和 15 组预测，仅提交 doc/experiments.md、doc/assets.md 和 exp/005-anchor-scoring/results/streamingbench-excl332-版本前十位.json，推送 origin HEAD。版本取最近一次影响运行源码或环境的提交。

### 可选的单策略计时

在空闲卡上执行 `GPU_IDS=5 LIMIT_VIDEOS=3 bash exp/005-anchor-scoring/run.sh profile`。固定种子 42，预热后按视频轮换五种策略顺序。测量解码至作答的总时间和峰值 CUDA allocated，排除加载模型的时间。输出到 assets/runs/005/profile-运行名/profile.json，不计入主结果和提交。合成测试使用 `python exp/005-anchor-scoring/test_protocol.py -v`。真实模型推理和性能测试只在服务器进行。
