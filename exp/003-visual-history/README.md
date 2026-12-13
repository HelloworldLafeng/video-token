# 实验 003｜用视觉历史选择补充 token

002 中，最久未选优先比逐帧随机高 0.33 个百分点，95% 区间包含零。003 检验三个问题。加入视觉内容后，准确率能否超过最久未选优先？在相同的候选位置中，按视觉差异选择是否优于随机？预筛能减少多少比较和实际耗时，又会损失或增加多少准确率？

## 服务器用法

在服务器容器的 Bash 中执行。下面以 GPU 5、7 为例，请按实际分配修改。首次使用需要已配置的 GitHub SSH 路由。已有 001/002 仓库会快进更新，复用环境、模型和数据。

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
  GPU_IDS=5,7 nohup bash exp/003-visual-history/run.sh >003.log 2>&1 </dev/null &
  echo "PID $!"
)
```

run.sh 默认运行主评测。启动时检查本地资产，缺失时调用 001 的 download.sh，沿用 scripts/hf-endpoint 或显式 HF_ENDPOINT。推理阶段离线。若只想测试一个视频，先用 `GPU_IDS=5 LIMIT_VIDEOS=1 bash exp/003-visual-history/run.sh`。限制模式与主评测的目录独立，只写 assets，禁止提交。

### 查看进度、续跑和提交

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
tail -30 003.log
bash exp/003-visual-history/run.sh status
```

状态命令会显示运行路径、文件数与失败数。各卡动态领取视频，按视频加锁并原子写入 sample_编号.json。详细进度在运行目录 gpu-编号.log。某个视频失败时保存 sample_编号.error 及堆栈，其他视频继续。确认上一轮退出且问题已处理后，重跑相同版本即可补齐缺失视频，卡数可改。

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
GPU_IDS=5,7 nohup bash exp/003-visual-history/run.sh >>003.log 2>&1 </dev/null &
echo "PID $!"
```

全部写入后自动核验并汇总。可用 `bash exp/003-visual-history/run.sh report` 重新汇总。看到 499/499 及“汇总已保存”后，确认登记表没有无关编辑，再执行：

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
bash exp/003-visual-history/run.sh submit
git status --short --branch
```

submit 重新核验视频、标注及 24 组预测，更新登记，仅提交 doc/assets.md、doc/experiments.md 和 exp/003-visual-history/results/streamingbench-excl332-版本前十位.json，再推送 origin HEAD。可先用 register 代替 submit 单独检查登记。代码版本取最近影响运行源码及环境的 Git 提交。原始记录和完整配置保存在 assets/runs/003/streamingbench-excl332-版本前十位/。

## 八种方法

沿用 [002](../002-position-history/README.md) 的冻结 LLaVA-OneVision Qwen2 7B、2 FPS、4 帧窗口、历史窗口抽样和回答方式。三种子 42、43、44，StreamingBench 有效集 499 个视频、2,495 题，统一排除已验证解码异常的 sample_332。每窗前 32 个 KeyDiff 锚点保持不变。每帧补充名额 k 等于该帧在第 33–64 名中的个数，先排除当前帧锚点，再选 k 个位置。k 为零时仍更新锚点。

| 方法 | 候选位置 | 从中选取 k 个的依据 |
|---|---|---|
| oldest | 全部非锚点 | 最久未选优先，与 002 相同 |
| pre_random | 最久未选的 2k 个 | 随机 |
| mean / pre_mean | 全部 / 最久未选的 2k 个 | 与历史平均方向的余弦相似度最低 |
| same / pre_same | 全部 / 最久未选的 2k 个 | 与同位置最近一次入选内容最不相似 |
| local / pre_local | 全部 / 最久未选的 2k 个 | 取 3×3 历史邻域内最高相似度，优先选择最高值最小的位置 |

**共享候选池。** 同一视频、种子、帧的四个 pre 组独立重放同一个 002 最久未选排程。时间戳只按锚点和该排程的前 k 个位置更新。这样预筛位置不会随各组后续决策分化，单独部署也只需 196 个时间戳。池内用另一份共同随机顺序打破平局。各组的视觉历史单独维护，只写入本组实际入选的锚点和补充位置。

**视觉历史。** 复用 SigLIP 投影前特征，池化到 14×14 后逐 token 做 L2 归一化。答题仍使用原始选中位置的投影后特征。先打分，再把本帧的入选内容写入历史。无可用历史的候选优先，同分按随机顺序。历史跨窗口保留，视频间重置。问题落在窗口中途时只用已到达部分，在历史副本上作答。只有完整窗口提交更新。选择历史包含曾经入选但已从回答上下文淘汰的内容。

- 全局平均按每个入选 token 等权。若历史有 n 个单位向量，均值为 μ，本帧选中 b 个单位向量 x，则更新 μ ← (nμ + Σx)/(n+b)。保留未重新归一化的均值，打分时才取单位方向。零均值视为无方向。只存一个向量和计数。相对逐一遍历全部历史，这将 m 个候选与 n 个历史向量的 O(mnd) 比较改为 O(md) 加 O(bd) 更新，d 为特征维度。平均方向不等价于最相似历史样本。
- 同位和邻域共用相同的网格定义。每格记录本组最近入选的单位特征。3×3 包含中心，边界裁剪，空格跳过。相邻格的上次入选时间可能不同。没有额外视觉网络或物体追踪。

## 统计与开销

主要比较同候选池内三种视觉策略分别减 pre_random。另报各直接策略减 oldest、同一策略预筛减直接、三个直接策略间的差异等。先按题平均三个种子的命中，再按视频整簇重采样 2,000 次，报告准确率差和未做多重校正的 95% 百分位区间。限制模式只有一个视频时不报告区间。覆盖度沿用 002 每连续 16 个采样帧补充位置的去重计数。

每个完整窗口最多有 752 个直接候选，预筛后共 64 个。3×3 每个候选至多 9 次点积。未分配名额的帧、无历史和边界会减少实际比较。主汇总 efficiency 按调用次数计均值，含临时窗口。每种方法按单个种子折算，分别记录候选数、实际历史点积数、CPU 选择耗时及持久状态数组字节数。准备特征的池化、归一化及 GPU 到 CPU 复制单独计时，在含准备时间的指标中按视觉策略各计一次。状态字节数不含临时数组、解释器及回答缓存。预筛仅减少打分范围，仍需准备整帧特征。24 组共享预填充，累计时间不能代表单个策略的推理延迟。

### 可选的独立计时

在空闲卡上运行，避免和主实验争用资源。不影响主结果和提交。

```bash
cd /workspace/experiment
GPU_IDS=5 LIMIT_VIDEOS=3 bash exp/003-visual-history/run.sh profile
```

取前 3 个有效视频，在列表第一张卡上热身后轮换八种方法的顺序。固定种子 42，每次只跑一种策略，计时范围包含视频解码、选择、推理和回答，前后同步 CUDA，排除模型加载。按最后一题对应时间折算每分钟耗时。输出峰值 CUDA allocated 及单视频明细至 assets/runs/003/profile-运行名/profile.json。少量视频的时间仅用于初步诊断。

本地合成检查：`python exp/003-visual-history/test_protocol.py -v`。真实模型推理和性能测量只在服务器执行。
