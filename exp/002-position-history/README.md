# 实验 002 · 网格位置的选择历史

001 的三个随机位置对照在一次评测中均高于对应的邻域策略。002 检验两个问题：让每个采样帧重新选择位置是否比沿用同一组位置更好？有意识地优先补充最久没有保留的位置，能否进一步提高问答准确率？排序“最久未选 > 逐帧随机 > 固定随机”是待验证的假设。

## 在服务器运行

在服务器容器的 Bash 中执行。已有 001 仓库时直接快进更新。下面以 GPU 5、7 为例，按实际分配改动。首次克隆复用服务器已配置的 GitHub SSH 路由。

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
  GPU_IDS=5,7 nohup bash exp/002-position-history/run.sh >002.log 2>&1 </dev/null &
  echo "PID $!"
)
```

环境沿用 001 的 Python 3.11 和锁定依赖。入口会激活 video-token，检查模型、标注和本次需要的视频。资产齐全时离线评测，缺失时调用 001 的 download.sh，默认走 scripts/hf-endpoint 指定的 HF-Mirror，可用 HF_ENDPOINT 覆盖。下载使用相同锁定版本和缓存。仅缺少已排除的 sample_332 不触发下载。

可选单视频检查使用 `GPU_IDS=5 LIMIT_VIDEOS=1 bash exp/002-position-history/run.sh`，状态查询时同样前置 `LIMIT_VIDEOS=1`。限制模式只写 assets 下的单独目录，禁止提交。直接运行完整评测无需先做单视频检查。

### 进度和断点续跑

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
tail -30 002.log
bash exp/002-position-history/run.sh status
```

状态会打印运行目录、已写入视频数和失败数。使用 `watch -n 30 'bash exp/002-position-history/run.sh status'` 定时刷新。每卡的详细日志在该目录的 gpu-编号.log。工作进程通过文件锁领取下一个空闲视频，无固定分片。每个视频的九组预测写入同一个 sample_编号.json，编号与数据集一致。写入采用原子替换。单个视频异常会留下对应的 .error 文件并继续处理其他视频。先查看报错并处理原因，待上一轮进程结束后执行：

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
GPU_IDS=5,7 nohup bash exp/002-position-history/run.sh >>002.log 2>&1 </dev/null &
echo "PID $!"
```

可调整卡数。相同代码及配置下复用已有结果，成功重试后清除该视频错误记录。代码版本取最近一次影响核心源码、运行脚本或环境的 Git 提交。主运行目录为 assets/runs/002/streamingbench-excl332-版本前十位，含 config.json。若记录损坏、题目或代码版本不符，先核对错误，勿用空文件补位。

### 核验与提交

499/499 写入后自动复核并打印汇总。必要时用 `bash exp/002-position-history/run.sh report` 重建。确认日志末尾显示“汇总已保存”后，运行以下命令：

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
bash exp/002-position-history/run.sh submit
git status --short --branch
```

submit 会重新核验所有题目、九种方法与种子组合的预测和有效选项，更新登记并仅提交 doc/experiments.md、doc/assets.md 和本次 results/streamingbench-excl332-版本前十位.json，然后推送 origin HEAD。汇总包含运行配置、排除信息和统计结果。请确保两份登记表中没有其他待提交编辑。若希望先检查文档，使用 `bash exp/002-position-history/run.sh register` 只生成结果并登记，再用 `git diff -- doc` 查看。已有 001 的日志及单视频输出均不加入提交。

## 实验协议

- 数据为 StreamingBench Real-Time Visual Understanding。001 中 sample_332 两次独立提取的文件哈希一致，均在解码 7,384 帧后报错，故预先排除 sample_332 的 5 题。固定其余 499 个视频、2,495 题。无其他自动排除。
- 直接复用 001 的数据、冻结 LLaVA-OneVision Qwen2 7B、2 FPS 时间戳采样、记忆窗口抽样、聊天模板和选项打分。以最新窗口及最多 63 个旧窗作答，每题各组最多 4,096 个视觉位置。一次视频编码共享同一模型，九种组合分别作答。
- 每个窗口最多 4 个采样帧，每帧 14×14 个位置。使用 001 的末层旋转后 Key，跨 KV 头平均，每帧按行展开后计算相邻差的 L2 范数。首位置为零，稳定排序。窗口内前 32 个位置为共享锚点，统计第 33–64 名来自各帧的数量，作为逐帧补充名额。所有组在对应帧从非锚点中无放回选取，共保留 64 个不同 token。所有方法在每帧的总名额与同窗 KeyDiff Top-64 相同。002 自身的三组构成主比较，不能直接把 001 的某个 Shuffle 当作同条件基线。

| 方法 | 补充位置的顺序 |
|---|---|
| fixed · 固定随机 | 每个视频和种子只生成一份 196 个位置的随机排列，所有帧沿用。跳过当前锚点，名额与锚点变化可能改变实际位置。 |
| fresh · 逐帧随机 | 逐采样帧生成独立随机顺序。第一帧与 fixed 共用排列。 |
| oldest · 最久未选 | 按位置上次入选的采样帧编号升序，未选过排在最前。相同时间用对应 fresh 顺序打破平局。 |

每个视频重置历史。oldest 记录该种子本组过去实际入选的全部位置，包括锚点。按帧顺序先选后更新，零补充名额的帧也更新锚点。跨窗口连续记录，不因问答阶段的窗口淘汰而重置。历史只需每个种子 196 个时间戳。该策略跟踪固定网格坐标，不跟踪物体身份。

问题只能使用时间戳不晚于提问的帧。若问题落在窗中，用已到达的部分单独计算锚点和名额，仅读取历史副本。完整窗口才提交历史，提问次数不影响后续选择。随机排列由视频名、种子和全局采样帧号确定，与 GPU、问题和重启次数无关。

## 统计与解释

每种方法使用种子 42、43、44。主指标为三种子平均准确率，另列各个种子的准确率和差值。两项主要配对比较为 fresh − fixed、oldest − fresh，补充报告 oldest − fixed。先在同一道题内平均三种子的命中，再按视频整簇有放回抽取 2,000 次，计算差值的 95% 百分位区间（百分点）。区间针对这三个固定种子下的视频抽样变动，未作多重比较校正。单视频不报告区间。

辅助统计将完整窗口按连续 16 个采样帧划分为不重叠块。每块只计算 128 个补充 token 覆盖了多少个不同二维坐标，按块与种子平均，最大值 128。尾部不足 16 帧和临时窗口不计入此统计，问题仍正常作答。该指标只能检验网格覆盖，无法单独证明保留了更多物体或更多语义信息。

本地合成检查可执行 `python exp/002-position-history/test_protocol.py -v`。实际推理、评测及耗时测量均在服务器完成。
