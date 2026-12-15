# 008　Ours + Recent-3 系统消息与视频结束向量消融

沿用 [007 的全量运行](../007-ovo-baselines/results/ovo-rt-bt-full-fps0.5-b776f49176.json)。**每个源视频只解码和编码一遍，每题只取一次视觉记忆，计算 B、C、D 三个独立读出。** 不执行 A、原版 Ours、ReKV、HERMES 或 MuKV。一次完整运行共 512 个视频、1,468 题、4,404 次新答案读出。各组不复用语言模型 KV，不将真实问答写回视觉记忆。

| 组 | 系统消息 | 视觉末尾的 image_newline | 计算方式 |
|---|---|---|---|
| A | 无 | 保留 | 只读 007 原版 Recent-3，HLD 命中 28 / 186 |
| B | 有 | 保留 | 只增加系统消息 |
| C | 无 | 去掉 | 只移除一个视觉结束向量 |
| D | 有 | 去掉 | 同时改变这两项 |

B 与 D 添加 `You are a helpful assistant.`。用模型多模态聊天模板生成系统消息，核对视频前的 13 个 token 与 007 外部组一致。C 保持原有 3 个前缀 token。移除的是模型学习的 `image_newline` 向量，保留问题前的文本换行。每题核对 B/C/D 的视频后文本 token 一致，选项仍按原序、按合法字母的下一 token logits 取最大值。无任务名称或真值输入模型。

## 服务器启动

首次克隆或更新共用以下命令。在服务器 Bash 中执行，示例使用 GPU 5、6、7。已有同一环境时脚本复用已安装依赖。仅运行 008，不下载外部模型代码。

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
  export GPU_IDS=5,6,7
  nohup bash -ec '
    bash exp/008-readout-ablation/run.sh run
    bash exp/008-readout-ablation/run.sh submit
  ' >>008.log 2>&1 </dev/null &
  echo "PID $!"
)
```

默认 `run` 包含资产准备。复用 001 的下载入口、模型、视频、标注和缓存。模型及视频缺失时按需补齐，默认使用 scripts/hf-endpoint，显式 HF_ENDPOINT 优先。单独准备可执行 `bash exp/008-readout-ablation/run.sh prepare`。单视频检查用 `GPU_IDS=5 LIMIT_VIDEOS=1 bash exp/008-readout-ablation/run.sh`，仅写入独立的临时结果目录，不参与正式汇总。完整运行无需先做单视频检查。

### 后续运行和断点

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
tail -30 008.log
bash exp/008-readout-ablation/run.sh status
```

工作目录为 `assets/runs/008/ovo-rt-bt-full-fps0.5-BCD-代码版本前十位/`。每卡一个进程，按视频动态领取，组内保存全部三种读出。每卡日志为 `gpu-编号.log`，每个视频的结果与错误堆栈位于 `ours_recent3/`。上一轮结束并处理错误后，使用同一代码版本执行下面的命令。已完成视频通过核验后跳过，若在视频中途失败，只需重算未完成的视频。

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
GPU_IDS=5,6,7 nohup bash exp/008-readout-ablation/run.sh >>008.log 2>&1 </dev/null &
echo "PID $!"
```

`run` 全部完成后自动汇总。若要手动重新汇总、提交，在确认进程结束后使用以下命令。首次启动命令已包含自动提交。

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
bash exp/008-readout-ablation/run.sh report
bash exp/008-readout-ablation/run.sh submit
git status --short --branch
```

`report` 仅用已有逐视频记录重建汇总，`register` 另行更新登记，`submit` 会核验并只提交 doc/experiments.md、doc/assets.md 和本实验 results/ 下包含配置的 JSON，随后推送。两份登记表应没有无关改动。上述操作均不启动模型。版本取最近影响运行入口和依赖的 Git 提交。007 的 METHODS 与 FPS 环境变量不会改变本实验。

## 数据与复用

- 固定 007 的数据版本、512 个视频及顺序、逐题时间戳、0.5 FPS、FP16、种子 42、16 帧写入和未满块刷新。直接复用 [007 Recent-3](../007-ovo-baselines/ours.py) 的视觉流程和 [007 回放](../007-ovo-baselines/stream.py)。提问时仅使用已到达帧。
- 007 未保存可直接送入语言模型的视觉向量，因此需重新执行一次视觉编码。B/C/D 共享相同选中位置、最近三帧、去重顺序、投影后向量和题目。运行耗时为三种读出共享的总成本，不按单个方法解读。
- A 组逐题记录从 `assets/runs/007/ovo-rt-bt-full-fps0.5-b776f49176/ours_recent3/` 读取。验证原始配置、题目和答案、帧数、最后时间戳、时间戳摘要、基础视觉位置摘要及 token 数。全量时还要复算 A 的准确率并与提交的 007 汇总核对。
- `reference_status=paired` 表示可与 A 配对。若 007 明细丢失或校验不一致，日志会说明原因，全量结果仍引用已提交的 A 汇总计算点差，所有涉及 A 的配对区间和翻转统计留空。恢复原始明细后可重新 `report`。B/C/D 间仍可配对。任何情况下都不补跑 A。

## 指标

主要比较 HLD 上 B−A、C−A、D−A 的百分点差。D−C 检验去掉结束向量后加系统消息的作用，D−B 检验有系统消息时去掉结束向量的作用，D−C−B+A 为交互项。

- 按 RT 和 BT 分层，以视频为单位对各组共同重采样 2,000 次，报告 HLD、RT、BT、两类均分、EPM 和 ASI 的配对 95% 区间。HLD 三项主比较另报 Bonferroni 校正区间。限制模式不计算区间。
- 保存各任务准确率、逐题总体准确率、HLD 与其余八项的命中数和字母分布诊断。双组翻转统计按 HLD 和其他题分别给出。HLD 的 margin 为正确选项 logit 减去最强其他选项 logit。
- 逐视频记录包含 1,468 题各自的 B/C/D 预测与合法选项 logits。提交的 `hld_details` 仅保留 186 道 HLD 题的 ID、视频索引、正确字母、可核验时的 A 预测和 B/C/D 的选项 logits（依次对应 A 至该题最后一个字母）。007 没有保存 A 组 logits。
- HLD 真值均为“无法回答”，其余任务原始选项不包含这一项。HLD 分数可以判断该项选中率的变化，不能单独衡量在可回答题上的误拒答率。
- 本地合成测试用 `python -m unittest discover -s exp/008-readout-ablation -v`。真实推理、评测和性能测量在服务器进行。
