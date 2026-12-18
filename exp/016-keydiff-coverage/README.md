# 实验 016　KeyDiff 评分与空间覆盖

固定问题不可见时的前 32 个锚点、每帧入选名额和作答流程，考察剩余 32 个位置继续按分数选取，还是跨帧轮换更有帮助。测量空间网格覆盖，不能据此推断物体身份或语义覆盖。

## 服务器一键运行

已有仓库可直接执行

```bash
cd /workspace/experiment && git pull --ff-only && GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 MAX_GPUS=4 bash exp/016-keydiff-coverage/start.sh
```

首次克隆或后续更新使用同一段命令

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
  bash exp/016-keydiff-coverage/start.sh
)
```

按分配范围修改显卡列表。只允许 5、6、7 时设 EXTRA_GPU_IDS 为空串。每张可见 A100 一份模型，启动前连续两次检查剩余显存至少 21 GiB、利用率不超过 25%，优先空闲显存充足的设备。服务器已具备的环境、模型和数据直接复用。不需要 014、015 的结果文件或视频缓存。

start.sh 清除 LIMIT_VIDEOS，后台配置并激活公共 video-token 环境，检查 OneVision 与 StreamingBench。缺失时调用 001 的准备入口，显式 HF_ENDPOINT 优先于 scripts/hf-endpoint。完整评测与核验后，自动提交两张登记表和四个小型结果文件。保持暂存区和两张登记表没有无关修改。

### 进度与恢复

```bash
cd /workspace/experiment
tail -f 016.log
# Ctrl+C 退出日志监控
bash exp/016-keydiff-coverage/run.sh status
```

看到 `016 submitted` 表示已推送。工作目录为 `assets/runs/016/streamingbench-excl332-keydiff-代码前十位/`，每卡日志为 gpu-编号.log。以视频为单位加锁，先原子保存轨迹，再保存包含校验和的 JSON。两者齐全才算完成。退出后同版本重新启动可续跑。配置或输入身份不一致时拒绝混用。失败记录在 sample_*.error，调度器会再尝试一次未完成的视频。若仅回传失败且尚未提交，在上一轮退出后执行 `bash exp/016-keydiff-coverage/run.sh submit`。本地结果已提交但仅推送失败时，解决网络或分支问题后执行 `git push origin HEAD`。

可选分步命令如下，正常使用一键入口即可。

```bash
cd /workspace/experiment
bash scripts/setup-env.sh
bash exp/016-keydiff-coverage/run.sh devices
bash exp/016-keydiff-coverage/run.sh prepare
GPU_IDS=5 EXTRA_GPU_IDS="" LIMIT_VIDEOS=1 bash exp/016-keydiff-coverage/run.sh run
unset LIMIT_VIDEOS
GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 MAX_GPUS=4 bash exp/016-keydiff-coverage/run.sh run
bash exp/016-keydiff-coverage/run.sh submit
```

限量模式只写 assets，禁止登记和推送。`run` 运行并汇总，`report` 单独重建统计及绘图数据，`register` 另更新登记表，`submit` 核验后提交推送，`run-submit` 连续运行全流程。运行合成检查可用 `python -m unittest discover -s exp/016-keydiff-coverage -v`。

## 评分定义与四组对照

沿用 [001](../001-anchor-context/README.md) 和 [002](../002-position-history/README.md) 的 StreamingBench 实时视觉理解设置。锁定相同标注、模型和排除列表。500 个原视频中排除无法正常解码的 sample_332，评测 499 个视频、2,495 题。BF16、2 FPS、默认 PyAV 解码、每帧 14×14 个位置、每四个采样帧保留 64 个 token，最多读取 64 个窗口。使用 001 原始读出和 image_newline，无额外 Recent-3、帧间标记或问题引导选择。此处专门检验早期观察，不和 OVO 主表混报。

旧评分是帧内展平相邻 Key 的 L2 距离。016 在新入口使用 [KeyDiff 论文第 3.2 节，式 7–8 后的实验设定](https://papers.neurips.cc/paper_files/paper/2025/file/0907335ecf28faf15be54485dbcbe70e-Paper-Conference.pdf#page=5)。式 8 先归一化每个 Key 后求平均，正文后续实验用原始 Key 的均值，016 采用后者。

1. 用无问题前缀和当前可见窗口进行一次 LLM 预填充。只取末层 RoPE 后的视觉 K，排除文本位置。
2. 对每个 KV 头 h，在当前窗口全部可见视觉位置上取原始 Key 的算术平均 μₕ。每个位置的分数为各头 −cos(kₕᵢ, μₕ) 的平均。先按头打分，后聚合。使用 FP32 与 eps=1e-8。
3. 按分数从高到低做全窗口稳定排序，平局按时间和行优先网格顺序。这里取末层、跨头聚合、选择视觉 embedding 并统一位置掩码，论文中应称为 **KeyDiff scoring adapted to visual token selection**。未复现完整逐层 KV 淘汰系统。

| 组别 | 标识 | 前 32 个 | 后 32 个 |
|---|---|---|---|
| A | top64 | 共享 Top-32 | 直接选择同次排序第 33–64 名 |
| B | fixed | 共享 Top-32 | 每个视频固定一份随机坐标顺序，逐帧跳过锚点 |
| C | fresh | 共享 Top-32 | 每帧在非锚点位置重新无放回抽取 |
| D | oldest | 共享 Top-32 | 优先选从未入选或最久未入选的坐标，使用 C 的随机顺序打破平局 |

B/C/D 每帧的名额由 A 第 33–64 名的帧号确定。各组按时间和网格顺序读出。Oldest 更新锚点和补充位置的时间戳。每视频重置一次，未满窗口只预览，不修改已提交历史。同一前缀的多个问题共用一次预览。所有组共享视频、视觉编码和当窗 Key 评分。A 每题只答一次，B/C/D 使用 42、43、44 三个种子，共 10 次独立读出，完整运行共 24,950 次。共享回放的耗时不用于宣称独立方法加速。

## 折线图和热力图

每个完整、不重叠的 16 帧块有四个窗口，补充位置共 128 个。以固定二维坐标为单位，跨帧相同位置只计一次覆盖。尾部不足 16 帧和临时预览不进入覆盖统计，但正常参与问答。历史在块间连续。

- anchor 为该块锚点覆盖的坐标集合 A。supplement 为后 32 个名额覆盖的坐标集合 S。overall 为 A∪S。additional 为 S∖A。块内有 128 次锚点选择和 128 次补充选择。
- 主图横轴为每块不同补充坐标数的均值，纵轴为 QA 准确率（百分数）。每组先平均同题不同种子，确定性 Top-64 不重复计数。覆盖率对所有完整块和该组的种子等权，准确率对题目等权。
- 热力图推荐用 p_supplement。每个格子的值为在一个完整块中至少被补充选过一次的概率。三组主图和固定随机对照都用相同的 0–1 色标。**196 个格子的值求和等于折线图的横坐标**。per_frame_supplement 是相同格子的逐帧入选频率，保留重复计数，不与上述概率混用。
- 每个视频、同一视频的所有问题与所有种子一起重采样。按 002 的随机种子进行 2,000 次配对视频 bootstrap。准确率以抽样题数为分母，覆盖率以抽样完整块数为分母。报告四个点的区间和六个方法差的未校正 95% 区间。不要用区间跨零证明等效。

### 随 Git 回传的文件

同一前缀位于 `exp/016-keydiff-coverage/results/`。以下任意绘图均不需模型或原始视频。

| 文件后缀 | 内容 |
|---|---|
| .json | 运行配置、四组均值、各随机种子的点、配对差值和区间、逐题预测。predictions 的列名见 prediction_columns，video_index 对应 config.videos |
| -points.csv | 每组一行，横轴 supplement_coverage，纵轴 accuracy_pct，另含各自区间、全部覆盖、新增覆盖和重复比例 |
| -heatmaps.csv | 每行一个格子。按 method 和 seed 筛选，主图用 seed=mean。cell=14*y+x，左上角为 (0,0)，y 向下、x 向右。含四种块覆盖概率及其分子、共同分母、锚点和补充的逐帧频率。另有 B/C/D 的单种子网格 |
| -videos.npz | allow_pickle=False 可读。cells[video,group,field,y,x] 为该视频跨块的原始累计量。fields 前四项是覆盖块数，后两项为选择次数。另存 videos、groups、blocks、frames、correct[video,group]，支持重分组与复算 |

示例按组准备左图与右图的数据：

```python
from pathlib import Path
import csv
import numpy as np

root = Path("exp/016-keydiff-coverage/results")
points_path = sorted(root.glob("*-points.csv"))[-1]
maps_path = points_path.with_name(points_path.name.replace("-points.csv", "-heatmaps.csv"))
with points_path.open(encoding="utf-8-sig") as f:
    points = {r["method"]: r for r in csv.DictReader(f)}
with maps_path.open(encoding="utf-8-sig") as f:
    maps = [r for r in csv.DictReader(f) if r["seed"] == "mean"]
for method, row in points.items():
    x, y = float(row["supplement_coverage"]), float(row["accuracy_pct"])
    grid = np.full((14, 14), np.nan)
    for r in maps:
        if r["method"] == method:
            grid[int(r["y"]), int(r["x"])] = float(r["p_supplement"])
    assert np.isclose(grid.sum(), x)
    print(method, x, y)
```

### 服务器明细

每视频的 sample_N.json 包含可见帧数、末帧 PTS、读出窗口末端、预测和对应 NPZ 的 SHA-256。sample_N.npz 保留以下数组。

- pts 为实际采样时间戳。ends 为每次选择结束时的累计采样帧数。只有 ends % 4 == 0 才会提交完整窗口。
- choices[选择调用,11,32] 的行序见 config.trace_rows。第一行是共享锚点，第二行是第 33–64 名，其余九行是三组各三个种子的补充位置。位置是窗口内的原始索引，依次用 divmod(index,196) 和 divmod(cell,14) 恢复帧号与格子。top_scores 为前 64 名的实际分数。
- block_counts[完整块,11,14,14] 为该块各位置的入选次数，顺序与 choices 相同。可以据此画单块重复次数图、按视频定制热力图或复算覆盖。大轨迹仅保留在 assets 下，不提交模型、视频或 Key 张量。
