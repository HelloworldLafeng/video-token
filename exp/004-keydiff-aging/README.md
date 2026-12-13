# 实验 004｜用 KeyDiff 变化调节视觉位置的老化速度

002 的最久未选策略（Oldest）只记录位置选择时间。003 中，直接用 3×3 局部历史比较比 Oldest 的平均准确率高 0.40 个百分点，但配对区间包含零，每次选择开销从 0.27 ms 增至 11.83 ms。004 检验能否复用已有的 KeyDiff 标量，让变化较大的位置更早获得刷新机会。主指标为动态老化相对 Oldest 的同题准确率差，另报告计算开销。

## 方法和对照

**模块一：估计刷新需求。** 复用 001 的 KeyDiff。对末层旋转后的 Key 跨 KV 头求平均，逐帧按行展开，计算相邻向量之差的 L2 范数，首位置为零。用帧内升序百分位 r 表示该位置当前的相对差异强度。196 个位置从 0 开始排名，同分取平均名次，再除以 195。动态老化使用同位置相邻采样帧的百分位变化幅度。这个量可能受到其他位置的影响，不能直接解释为物体运动或实际语义变化。

**模块二：按需老化与刷新。** 用 a 表示距上次入选的采样帧数，p 表示上一采样帧的 r，s 表示本组上次入选时的 r。λ 固定为 2。每帧先计算优先级，从非锚点中按分数从高到低补足名额，再将本帧锚点和补充位置的年龄归零。未入选位置在 A–D 中只累积自然时间，E 还累积变化产生的增量。

| 组别 | 排序优先级 | 检验目的 |
|---|---|---|
| A · oldest | a | 复现 002 的最久未选优先 |
| B · current | a + 2r | 当前差异强度能否改善排序 |
| C · previous | a + 2 abs(r − p) | 用相邻采样帧变化替代当前强度 |
| D · selected | a + 2 abs(r − s) | 把参考点改为该位置上次入选时刻 |
| E · dynamic | 上帧有效年龄 + 1 + 2 abs(r − p) | 从上次入选以来逐帧累计变化 |

C 和 E 的变化信号相同。若一个已入选位置的 r 从 0 跳到 1，下一帧维持 1，且这两帧均未入选，C 第二帧的优先级为 2，E 为 4。瞬时变化在 E 中保留到该位置下一次入选。D 的参考点只在入选时更新，C/E 每个采样帧更新，即使该帧没有补充名额。

- 每帧内从未入选的位置始终最优先，彼此随机打破平局。五组共用与 002 一致的视频、种子、采样帧号生成的随机排列。每个视频重置历史，跨窗口保持，不因回答时淘汰旧窗而重置。
- 实现使用定点整数，390 单位等于一个采样帧的自然年龄。并列名次和分数加成可精确表示。A/B 每格只有一个 int32 年龄，C/D/E 另存一个 int32 参考百分位。每种方法每个种子的状态数组分别为 784 或 1,568 字节，无额外视觉模型、网格特征搬运或高维特征历史。
- 固定 LLaVA-OneVision Qwen2 7B、2 FPS，每 4 个采样帧一窗。保留原始 KeyDiff 前 32 个锚点，按第 33–64 名所在帧分配 32 个补充名额。每窗保留 64 个唯一 token，答题最多读 64 个窗口。窗口中途提问时按已到达帧临时选择，用历史副本计算，只有完整窗口提交状态。问题内容不参与选择。
- 复用 [002 的有效集及配置](../002-position-history/README.md)，StreamingBench 499 个视频、2,495 题，排除已验证损坏的 sample_332。三个种子 42、43、44，共 15 组预测。

## 如何读结果

主要看 E−A，检验完整策略。B−A 检验当前强度修正，C−B 检验变化与强度的差异，D−C 检验参考时刻，E−C 检验是否值得累计同一信号。另报 C−A、D−A、E−D。同题先平均种子，再按视频配对重采样 2,000 次，报告百分点差与 95% 百分位区间。单视频不报区间，探索性比较未做多重校正。

- **选择开销**按窗口调用统计，包含临时窗口。分别报告 CPU 选择器耗时和加上百分位计算的耗时，后者只对 B–E 各计一次。共享模型推理、KeyDiff 和共同预算分配不计入。状态字节数不含临时数组。单策略端到端耗时另测。
- **位置替换率**按同种子、同完整窗口计算，与 A 相比换掉的补充 token 比例，按帧号及网格坐标匹配。**覆盖度**统计每连续 16 个完整采样帧内 128 个补充名额覆盖的不同网格坐标数。两项诊断均不含临时窗口，不能单独证明问答收益。
- 配置和逐视频结果位于 assets/runs/004/streamingbench-excl332-版本前十位/。代码版本取最近影响核心源码或环境的提交。完整汇总在本目录 results/，包含配置和排除信息。检查用 `python exp/004-keydiff-aging/test_protocol.py -v`，实际推理和性能评测在服务器执行。

## 服务器运行

在容器的 Bash 执行。首次克隆使用服务器已配置的 GitHub SSH 路由，下次直接更新。请按分配修改 GPU_IDS。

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
  GPU_IDS=5,7 nohup bash exp/004-keydiff-aging/run.sh >004.log 2>&1 </dev/null &
  echo "PID $!"
)
```

复用公共环境及 001 的模型、数据、缓存。资产缺失时入口自动调用 exp/001-anchor-context/download.sh，默认 HF-Mirror，显式 HF_ENDPOINT 优先。检查通过后离线推理。首次也可单独执行 `GPU_IDS=5 LIMIT_VIDEOS=1 bash exp/004-keydiff-aging/run.sh`，结果与主评测隔离，禁止提交限制模式。

### 进度、重启与汇总

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
tail -30 004.log
bash exp/004-keydiff-aging/run.sh status
```

状态命令显示运行目录，每张卡的进度在该目录 gpu-编号.log 中。多卡按空闲情况领取视频。单视频报错保存 sample_编号.error，其余视频继续。上一轮结束并处理错误原因后可重跑，已完成的结果自动跳过，可改变 GPU 数量。

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
GPU_IDS=5,7 nohup bash exp/004-keydiff-aging/run.sh >>004.log 2>&1 </dev/null &
echo "PID $!"
```

全部写入后自动核验并汇总。也可以用 `bash exp/004-keydiff-aging/run.sh report` 重建。确认 499/499、日志显示“汇总已保存”且两份登记文档没有其他待提交编辑后，执行：

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
bash exp/004-keydiff-aging/run.sh submit
git status --short --branch
```

submit 会重查所有题目及 15 组预测，仅提交 doc/experiments.md、doc/assets.md 和本次 results/streamingbench-excl332-版本前十位.json，推送 origin HEAD。若要先看登记内容可使用 register，之后再运行 submit。

### 可选单策略计时

```bash
cd /workspace/experiment
GPU_IDS=5 LIMIT_VIDEOS=3 bash exp/004-keydiff-aging/run.sh profile
```

在空闲卡上热身，按视频轮换五组运行顺序，固定种子 42。测量视频解码、选择到作答的总时间及峰值 CUDA allocated，排除模型加载，按最后一题时间折算每分钟耗时。输出到 assets/runs/004/profile-运行名/profile.json，不随主结果提交。该诊断不影响主评测启动、汇总或提交。
