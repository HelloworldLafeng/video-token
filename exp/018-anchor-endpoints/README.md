# 实验 018　固定逐帧名额，比较 Anchor 与 Sweep 的两个端点

论文第 5.4 节要回答的问题是，给定各帧能保留的位置数，32+32 混合选点的问答表现能否同时超过两种单一的帧内选点规则？只运行 64+0、0+64。32+32 直接读取 [014 的同轮汇总](../014-auto8/results/ovo-rt-bt-full-fps0.5-auto8-2d0b7bb010.json) 中 `ours_recent3`（Recent-3 E）的 1,468 个预测与实测时间。[015](../015-anchor-ratio/README.md) 的 16+48 与 48+16 可用于展示中间比例，本轮不加载其测量结果。

## Sweep 如何独立选点

每四个采样帧共 64 个名额。三组先按时间差异做同一份全局稳定排序，统计前 64 名各来自哪一帧。例如四帧分别分到 9、25、18、12 个名额。即使一个锚点都不留，Sweep 也知道每帧需要选多少个坐标。

| Anchor + Sweep | 帧内保留哪些位置 | 来源 |
|---|---|---|
| 64+0 | 直接保留全局前 64 名的坐标，无需记录上次入选时间 | 018 |
| 32+32 | 保留前 32 名，按第 33–64 名的逐帧计数从非锚点中补齐，并更新两类位置的时间戳 | 014，只读 |
| 0+64 | 只使用前 64 名的帧号，按各帧名额从全部 196 个坐标中选最久未入选的位置 | 018 |

0+64 在每段视频开始时把所有坐标的时间戳置为 −1。第一次有名额时，所有位置并列，沿用 006 的视频、帧号和种子 42 决定的随机排列打破平局。以上例为例，第一帧从中取 9 个坐标并记录当前帧号。第二帧优先在另外 187 个位置中取 25 个。坐标都选过后继续按最早的时间戳优先。无名额的帧不更新位置记录。每个视频的历史都从头开始。

因此，论文中建议将 0+64 标为**固定逐帧名额，帧内全部按历史选点**。两组对照检验的是混合选点的作用。0+64 仍用时间差异分配帧间名额，无法单独检验取消整个 Anchor 模块的效果。这两组也无法比较 Sweep 与逐帧随机补充的优劣。

## 服务器启动

已有仓库在 `/workspace/experiment` 时可直接执行。显卡列表按服务器分配设置。若仅可用 5、6、7 号卡，将 `EXTRA_GPU_IDS` 设为空串。

```bash
cd /workspace/experiment && git pull --ff-only && GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 MAX_GPUS=4 bash exp/018-anchor-endpoints/start.sh
```

首次克隆和后续更新也可共用以下入口。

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
  bash exp/018-anchor-endpoints/start.sh
  tail -n 40 -f 018.log
)
```

`start.sh` 在后台运行 `scripts/setup-env.sh` 并通过 `run.sh` 激活公共 `video-token` 环境。复用 001 的权重与 OVO-Bench 资产，缺失时调用同一下载入口。显式 `HF_ENDPOINT` 优先于 `scripts/hf-endpoint`。随后校验输入、依次运行 64+0 与 0+64、生成报告、登记、提交并推送。保持两张登记表和暂存区无无关修改。日志出现 `018 submitted` 表示推送完成。Ctrl+C 只退出日志跟踪。

## 协议与核验

- 沿用 [014](../014-auto8/README.md) 的冻结 OneVision 7B、FP16、0.5 FPS、AUTO-8 解码、16 帧写入批次与原始提问时间。512 个视频、71,688 个采样帧、837 道 RT 和 631 道 BT 题。仅按候选字母打分。每卡一个进程，沿用 014 的设备准入、合成预热和独立计时。
- 每段视频只看已到达帧。未满四帧时也分配 64 个名额，预览只更新临时副本，满窗后重新计算并提交历史。保留最多 64 个稀疏窗口，读出时补齐最近三帧、去重，按非空帧插入文本换行。系统消息、读出路径与 014 一致。
- 优先读取服务器 `assets/runs/014/` 的校验记录。记录缺失或已过期时，只在 `assets/runs/018/` 下重建 CPU 解码校验。按 014 的内容摘要核对视频顺序、逐题前缀和采样帧。两种情况均不启动 014 的任何模型任务。
- 两个新组逐窗核对帧配额，包括未满窗预览。逐题核对可见前缀、近期去重补充量、视觉位置数、非空帧数、换行数和总输入长度。有 014 逐视频断点时，额外逐题核对该视频的原始布局和预测。没有旧断点时，仍与 Git 中的 014 逐题预测配对，长度仅能与 014 的均值和最大值核对。JSON 的 `checked_014_question_layouts` 记录能逐题核验布局的题数。
- 主指标为各端点相对 32+32 的两类均分差，正值表示该端点更高。RT 六项、BT 三项分别等权，再对两类等权。沿用 015 的统计口径，按 RT/BT 分层、同视频配对重采样 2,000 次，报告普通 95% 区间及两个主比较的 Bonferroni 校正区间（各 97.5%）。同时列出九项成绩、同题改对和改错、读出长度、分阶段用时和显存。时间比较跨轮，主要用于检查开销。若两个校正区间上界均小于零，才有统计证据支持混合配置同时高于这两个端点。

## 进度、恢复与输出

```bash
cd /workspace/experiment
bash exp/018-anchor-endpoints/run.sh status
tail -n 40 -f 018.log
```

断点按代码版本隔离，位于 `assets/runs/018/ovo-rt-bt-full-fps0.5-auto8-endpoints-<代码前十位>/anchor-{64,0}/`。每组保留逐视频 JSON、窗口配额、异常与每卡日志。中断后用同一版本重启，跳过已完成的视频。若仅需回传，使用 `bash exp/018-anchor-endpoints/run.sh submit`。已提交但推送失败时，检查远端分支后用 `git push origin HEAD`。

分步调用 `run.sh` 时，`prepare` 仅准备和核验输入，`run` 运行并汇总，`report` 只重建汇总，`register` 同时登记，`submit` 再提交和推送，`run-submit` 连续执行全部步骤。仅提交 `doc/experiments.md`、`doc/assets.md` 和本目录 `results/` 下含配置与预测的 JSON 及三行 CSV。CSV 沿用 015 字段名，`oldest` 即 Sweep。

本机可执行 `python -B -m unittest discover -s exp/018-anchor-endpoints -v` 检查选择、时间顺序、读出布局、配对汇总与调度。测试使用合成输入，不产生模型评测成绩。
