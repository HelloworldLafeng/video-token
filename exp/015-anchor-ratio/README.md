# 实验 015　Anchor 与 Oldest 的预算比例

以 [014](../014-auto8/README.md) 的 Ours（Recent-3 E）为 50/50 对照。只在 014 完成之后测试以下两个新比例。014 的方法列表、代码版本、全量采样校验和主结果均保持原样。

| Anchor / Oldest | 每个四帧窗口的名额 | 运行方式 |
|---|---|---|
| 25% / 75% | 16 + 48 | 015 单独回放 |
| 50% / 50% | 32 + 32 | 只读 014 的 Ours 结果 |
| 75% / 25% | 48 + 16 | 015 单独回放 |

## 一键排队

已有仓库直接执行

```bash
cd /workspace/experiment && git pull --ff-only && GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 VERIFY_WORKERS=8 MAX_GPUS=4 bash exp/015-anchor-ratio/start.sh
```

首次克隆或后续更新可用同一段命令

```bash
(
  set -e
  cd /workspace
  if [ ! -d experiment/.git ]; then
    git clone git@github.com:HelloworldLafeng/video-token.git experiment
  fi
  cd experiment
  git pull --ff-only
  export GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4
  export VERIFY_WORKERS=8 MAX_GPUS=4
  bash exp/015-anchor-ratio/start.sh
)
```

只需启动这个入口。按分配范围指定显卡。若 014 已在服务器运行，不要中断它。队列等待 014 的运行锁释放，若 014 已提交结果则直接进入 015。若 014 尚未运行或只完成了一部分，队列通过公共环境配置及 014 的 run-submit 自动启动或续跑，补齐缺失资产、验证、测速和回传。014 没有完成时不启动 015。使用同一台服务器的仓库，保留 assets/runs/014 中的验证记录和逐视频结果，勿在运行中修改登记表或暂存区。

优先读取 014 提交 2d0b7bb010 的运行目录。014 和 015 分别提交并推送结果。启动时的环境配置、排队和 015 日志写入 015.log，014 仍使用 014.log。第二阶段只使用已核验的 014 资产和公共环境。脚本不会从 015 触发其他消融实验。

```bash
cd /workspace/experiment
tail -f 014.log 015.log
# Ctrl+C 仅退出日志
bash exp/014-auto8/run.sh status
bash exp/015-anchor-ratio/run.sh status
```

最终看到 `015 submitted` 表示两组比例已汇总并推送。若意外中断，直接重启一键入口，自动跳过完整的 014 和已完成的新比例视频。若仅需重新提交 015，退出旧进程后用 `bash exp/015-anchor-ratio/run.sh submit`。单独使用 `run.sh run`、`report`、`register` 和 `submit` 均要求本机已有完整的 014 结果及服务器断点。登记与提交只涉及 015 的汇总 JSON、CSV 以及两张登记表。

## 控制变量

比例仅针对每窗 64 个稀疏位置。窗口未满又遇到问题，沿用原来的临时预览策略。位置选择使用 006 的 time_time 策略，保持时间差异分数、全局稳定排序、逐帧总配额、Oldest 同龄随机顺序和种子 42。对全局前 64 名中的帧号在第 16、32 或 48 名处分割，前一段为锚点配额，后一段为各帧的 Oldest 配额。同一帧内先选锚点，再由 Oldest 在剩余位置中补齐，历史按真实选择独立更新。各组加载私有的 006 策略模块，其他实验不受影响。

Recent-3 额外保留、最近位置去重、最多 64 个历史窗口、帧间换行、模型、提示、AUTO-8、0.5 FPS、16 帧批次与原始时间线不变。两组分别对 512 个视频、1,468 题独立计时。复用 014 的 GPU 准入、预热和计时函数。每组单独使用全量 71,688 个采样帧，每题一次读出。每窗配额的比例不等于最终读出序列的成分比例。

每个视频核验完整窗口的实际 Anchor 和 Oldest 配额，逐题对照 014 的视频前缀、视觉位置数、Recent-3 补充量、非空帧数、换行数及模型输入长度。若长度或前缀发生变化，停止该视频的结果写入并保留异常记录。

## 汇总

主要指标为相对 32+32 的 RT/BT 两类均分变化。按视频进行 2,000 次 RT/BT 分层配对重采样，报告普通 95% 区间和两个主对比的 Bonferroni 校正区间。另列九项任务、逐题改对与改错、视觉位置摘要变化、上下文长度、分项时间和显存。报告只用于比较三个比例，不自动改变论文主方法。

运行目录为 `assets/runs/015/ovo-rt-bt-full-fps0.5-auto8-split-代码前十位/`，下设 anchor-16 与 anchor-48。配置、预测与结果汇总位于本实验 results 目录。可运行 `python -m unittest discover -s exp/015-anchor-ratio -v` 检查选择器、部分窗口、逐帧配额及只启动两个新比例。
