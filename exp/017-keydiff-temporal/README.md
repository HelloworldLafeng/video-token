# 实验 017　KeyDiff 与 Temporal Difference

在不知道问题的情况下，为每个窗口选择 32 个锚点，需要为此运行语言模型吗？在 016 的同一份 StreamingBench 上比较两种选择器，固定总预算、随机补充规则和问答模型。核心指标是同题准确率、选择耗时、两路锚点重合率。

## 服务器一键运行

首次克隆和已有仓库使用同一段命令。

```bash
(
  set -e
  cd /workspace
  if [ ! -d experiment/.git ]; then
    git clone git@github.com:HelloworldLafeng/video-token.git experiment
  fi
  cd experiment
  git pull --ff-only
  GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 MAX_GPUS=4 bash exp/017-keydiff-temporal/start.sh
)
```

start.sh 在后台运行公共 scripts/setup-env.sh，随后 run.sh 激活 video-token，检查模型和视频，缺少时调用 001 的准备入口。默认读取 scripts/hf-endpoint，显式 HF_ENDPOINT 优先。已有 016 模型和数据可以直接复用。016 的汇总和逐视频文件随仓库分发，无需服务器保留 016 断点。

同 016，每张可用 A100 一个进程，两路同卡配对。按可见设备过滤，连续两次检测空闲显存至少 21 GiB、利用率至多 25%，按空闲显存排序，最多用四张。若只分配了 5、6、7，把 EXTRA_GPU_IDS 设为空串。启动时串行加载模型并预热，之后按视频动态领取任务。保留两份登记表和暂存区干净，以便完成后自动提交。

### 查看进度与恢复

```bash
cd /workspace/experiment
bash exp/017-keydiff-temporal/run.sh status
tail -f 017.log
```

主日志显示工作目录和每卡日志位置。按 Ctrl+C 只退出日志查看。全量目标为 499/499、2,495 题、14,970 次回答。看到 017 submitted 才表示已完成汇总和 Git 推送。断点按代码版本、配置和视频隔离，系统中断后重跑 start.sh 可以续跑。若报告已生成但推送失败，解决 Git 问题后运行 bash exp/017-keydiff-temporal/run.sh submit，无需再次推理。

### 分步操作

```bash
bash scripts/setup-env.sh
exp=exp/017-keydiff-temporal
bash "$exp/run.sh" devices
LIMIT_VIDEOS=2 bash "$exp/run.sh" run
bash "$exp/run.sh" prepare
bash "$exp/run.sh" run
bash "$exp/run.sh" report
bash "$exp/run.sh" submit
```

小样本使用独立目录，无法登记或推送。全量一键入口会清除 LIMIT_VIDEOS。CPU 合成测试可用 python exp/017-keydiff-temporal/test_017.py 运行。

## 对照协议

与 [016](../016-keydiff-coverage/README.md) 共用 OneVision 7B、BF16、2 FPS、视频顺序和原始提问时刻。排除已记录解码损坏的 sample_332。每窗最多四帧，每帧 14×14 个位置。使用 001 的历史窗口采样、最多 64 窗、提示和选项读出。两组分别独立重算，每题每组使用 42、43、44 三个随机种子。共享一次视觉提取和投影，问答只读各自选择的 token。

| 方法 | 选择依据 |
| --- | --- |
| KeyDiff Top-32 + Random-32 | 沿用 016 的负余弦实现。当前窗口投影后的视觉 token 加固定前缀做一次 LLM 前向，取末层 RoPE 后视觉 Key，剔除前缀。逐头计算各位置与该头原始 Key 均值的负余弦，最后在头间平均。 |
| Temporal Difference Top-32 + Random-32 | 沿用 006 的投影前 SigLIP 特征。池化并归一化，与上一采样帧同位置计算 1 减余弦相似度。首帧与本帧单位特征的平均方向比较，跨窗只携带上一完整窗末帧。 |

两组分别在可见窗口内全局稳定降序，取前 32 个锚点。各组按自身第 33–64 名的逐帧数量分配补充名额，依次从对应帧非锚点里随机取足。共享 002 Fresh 的视频、种子、采样帧编号对应的随机排列。候选集或名额不同会导致补充位置不同。这个实验同时比较评分对锚点和逐帧配额的作用。窗口未满即提问时只读已到达帧，重复提问复用同一前缀，预览不改变下一次选择的历史。

## 指标

- 准确率按题统计后对三种子平均，报告 Temporal Difference 减 KeyDiff 的百分点差。逐题核对 016 的问题、答案和可见帧数，另记本次 KeyDiff 与 016 Fresh 的预测变化。
- 选择耗时以完整四帧窗口为主。每卡预热三个窗口及一次问答。按视频序号和调用序号交替先后顺序，采用 CUDA 同步的墙钟时间。score 包含 KeyDiff 获取 Key 的 LLM 前向，或 Temporal Difference 特有的池化、差异和状态更新，均计入分数回传。selection 再包含排序、配额、种子 42 的一次随机补充和索引排序。额外两个种子、解码、共享视觉编码和投影、联合提取、问答和落盘均在计时外。选择加速为两路完整窗口选择总时间之比，分子是 KeyDiff。另报各执行顺序、短窗预览和全部调用。
- 重合率只比较两组 Top-32，同一采样帧且网格坐标一致才算命中。设单窗交集为 k，主指标为 k/32 的均值，同时报告 k 的分布和逐窗 Jaccard 均值。逐帧锚点数分别为 a、b 时，累加 min(a,b) 得到配额允许的最大交集，累加 a×b/196 得到按当前名额独立均匀选点的期望交集。两者用于解释帧间配额对重合的影响。
- 按视频配对重采样 2,000 次，以 2.5% 和 97.5% 分位数给出区间。种子在视频内配对，时间和重合率按窗口加权，准确率按题加权。

## 回传和绘图

全量完成后自动登记 doc/experiments.md、doc/assets.md 及本目录 results 下同前缀的五个文件。

| 后缀 | 用法 |
| --- | --- |
| .json | 配置、汇总、配对差值与区间、0–32 交集直方图、逐题答案与预测、硬件和执行顺序诊断 |
| -points.csv | 准确率与选择耗时散点及误差线，另有单种子准确率、评分和排序补充耗时、P50、P95 |
| -windows.npz | 逐窗计时、两组全部锚点、逐帧配额、交集、采样 PTS 和逐视频答对数，可重画分布和空间热力图 |
| -examples.jpg | 8 个预选视频各一个完整窗口，每行四帧，按模型输入对齐为 336×336 缩略图，未画掩码 |
| -examples.json | 每帧对应的视频、零起始采样编号、秒数、缩略图左上角及 keydiff_only、temporal_only、shared 三组格号 |

图例预先按 016 的采样帧数排序，分成八段，每段取中间视频的中间完整窗口。选择过程不使用重合率或答题表现。每帧格号 cell 对应 (y,x) = divmod(cell,14)，格宽高均为 24 像素。展示双路锚点时直接使用三组互斥格号。

读取所有窗口时，方法轴依次是 KeyDiff、Temporal Difference，计时轴依次是评分、完整选择。ends 为视频内已到达的采样帧数。pts 按视频串接，以 frames 划分。correct 轴为视频、种子、方法，devices 每行是卡号、设备名和 Torch 版本。

```python
import numpy as np
with np.load(path, allow_pickle=False) as z:
    full = z["ends"] % 4 == 0
    times_ms = z["times_s"][full] * 1000
    anchors = z["anchor_deltas"][full].cumsum(axis=-1)
    local_frame, cell = np.divmod(anchors, 196)
    y, x = np.divmod(cell, 14)
    sample_index = z["ends"][full, None, None] - 4 + local_frame
    video_index = z["video_index"][full]
    pts_s = z["pts"][np.r_[0, z["frames"].cumsum()[:-1]][video_index, None, None] + sample_index]
```

服务器 assets/runs/017 下逐视频保留 JSON 与 SHA-256 校验的 NPZ。scores 是逐窗两路完整 FP32 分数，短窗尾部补零。choices 轴为调用、方法、四类位置、32 个索引，四类依次是按分数排名的锚点和三个种子的随机补充。局部索引为帧偏移×196 + cell。example_rgb 保存预选帧归一化前的模型输入。原视频、全量分数和逐视频断点留在服务器。
