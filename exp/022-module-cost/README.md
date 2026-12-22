# 实验 022　Anchor 和 Sweep 分别消耗多少时间与存储？

保持 [014 主配置](../014-auto8/README.md) 的每四帧 32 个锚点和 32 个补充位置。两项对照共用一次视频回放。Anchor 的比较截止到锚点与逐帧名额，Sweep 的比较从相同的锚点与名额开始。分别计时，单独核算显存和主存。

## 在服务器启动

已有仓库时直接执行以下命令。按实际分配调整显卡。例如只允许使用 5、6、7 号卡时，将 `EXTRA_GPU_IDS` 设为空串。

```bash
cd /workspace/experiment && git pull --ff-only && GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 MAX_GPUS=4 bash exp/022-module-cost/start.sh
```

首次克隆与后续更新可共用下面的入口。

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
  bash exp/022-module-cost/start.sh
)
```

入口立即返回 PID。后台运行 `scripts/setup-env.sh`，激活公共 `video-token` 环境，检查模型和数据集，按需调用 001 的下载入口。显式设置的 `HF_ENDPOINT` 优先于 `scripts/hf-endpoint`。优先复用 014 的解码校验，记录缺失或过期时在 022 目录重建 CPU 校验并比对原始输入摘要。无需重跑此前实验。结果通过核验后自动登记、提交、推送。避免在运行期间修改登记表和暂存区。

可另行查看进度与日志。

```bash
cd /workspace/experiment
bash exp/022-module-cost/run.sh status
tail -n 40 -f 022.log
```

Ctrl+C 只退出日志跟踪。看到 `022 submitted` 表示结果已推送。日志和逐视频断点位于 `assets/runs/022/ovo-rt-bt-full-fps0.5-modules-<代码前十位>/`。同版本重启跳过已保存的记录。未完成时可查看各卡日志及 `modules/*.error`。分步执行可用 `run.sh prepare`、`run`、`report`、`register`、`submit` 或 `run-submit`。仅回传失败时用 `bash exp/022-module-cost/run.sh submit`，若已提交仅推送失败，解决网络或分支问题后执行 `git push origin HEAD`。

## 对照与时间边界

沿用 014 的 OneVision 7B、FP16、A100 每卡一进程、AUTO-8、0.5 FPS、种子 42 和 16 帧写入批次。保留全部 512 个视频、1,468 个原始提问时刻、顺序与可见前缀，共 71,688 个采样帧。每个提问边界刷新已到达的帧，未满窗只在状态副本上预览 Anchor 和 Sweep，继续到达后按完整窗口更新。重复提问不重复推进状态。选点函数不接收问题和标签。正式评测不生成答案。

按 014 的帧数记录，预计有 17,738 个完整四帧窗口、4,252 个完整的 16 帧块。6 段视频不足一窗，只做前缀与预览核验。各卡使用通用加载器的合成预热，另预热四个完整窗口的全部选择器。每窗两种评分器交替执行，四种补充方法轮换先后顺序，均使用同一批输入。计时前同步 CUDA，GPU 结果阻塞回传，CPU 侧用单调时钟。每批统一执行的视觉编码与多模态投影不计入任何一方。测量以每个四帧窗口独立执行，不能把各项相加当作完整系统的端到端耗时。

| 模块 | 行名 | 评分或搬运阶段 | CPU 选点阶段 |
|---|---|---|---|
| Anchor | anchor | 对投影前特征池化、归一化，与上一帧同坐标比较，更新上一帧状态并回传分数 | 按 006 做全局稳定排序、逐帧配额和锚点选择 |
| Anchor | keydiff | 无问题前缀与投影后的位置进入语言模型，取末层 RoPE 后视觉 Key，按头计算相对该头原始 Key 均值的负余弦，跨头平均并回传 | 同上，按自己的分数计算名额 |
| Sweep | sweep | 无额外特征回传 | 按 006 选择最久未入选坐标，更新锚点和补充位置的时间戳 |
| Sweep | random | 无额外特征回传 | 从当帧非锚点中无放回重抽 |
| Sweep | same | 回传 Anchor 已产生的归一化视觉网格 | 使用 003 的同位置历史特征比较和更新 |
| Sweep | local | 同上 | 使用 003 的 3×3 邻域历史特征比较和更新 |

四种补充方法都从视觉 Anchor 输出开始，复用相同的 32 个锚点、各帧名额与按视频和帧号确定的随机顺序。各自计入排列生成、选点、历史更新和输出排序，不共享可变历史。视觉比较的两组分别测量一次必要的特征搬运，不重复收费池化与归一化。索引提取后的向量收集、近期完整帧缓存、稀疏窗口存储及问答不属于选点模块。017 的对照使用不同数据、精度及随机补充，本次倍数与 017 分开报告。

## 存储口径与结果解释

- `history_gpu_bytes` 与 `history_cpu_bytes` 按实际张量和数组的有效字节统计每视频的跨窗选择状态。Anchor 保存一帧 FP32 特征，大小为 196 × 特征维数 × 4。Sweep 仅维护 196 个 int64 时间戳，共 1,568 字节。两个视觉历史对照还需特征网格与有效位。随机重抽不保留坐标历史。KeyDiff 的固定前缀嵌入另列 `fixed_prefix_gpu_bytes`。
- `peak_extra_gpu_bytes` 为每次调用前重置 PyTorch 峰值计数后，峰值已分配显存减调用前已分配显存，取所有完整窗的最大值。基线包括模型权重、已有选择状态和公共特征。峰值可能包含本次创建的新状态，不能直接与持久状态相加。CPU 算法此列为零时仍要查看主存。
- `to_host_bytes` 是每窗传回主存的分数或特征有效字节。另在每个有第五个完整窗的视频上，复制历史状态，在计时以外用 tracemalloc 单独执行 CPU 阶段。列 `cpu_traced_peak_bytes` 为可追踪的 Python / NumPy 临时分配峰值，输入数组、状态副本与原生未追踪分配在外，不能替代进程 RSS。记录有效样本数，缺失时留空。
- CSV 以毫秒/完整四帧窗口给出评分或搬运、CPU 选点、合计均值、中位数和 P95。每窗等权。`time_over_vaster_module` 分别以 Anchor 和 Sweep 的总时间为分母，大于 1 表示对应的 VASTER 模块更快。对 Sweep 另报每个不重叠 16 帧块中 128 次补充覆盖的不同网格坐标数和重复率，排除锚点。覆盖数不度量物体数量或问答准确率。
- 若保留 014 的逐视频断点，汇总另外核对主路径每题的稀疏位置摘要，差异题号与缺失视频见 `layout_014`。这项诊断不筛样本。发现不一致时先排查数值精度、批处理和实现，再引用结果。

仅提交两张登记表及本目录 `results/` 下同一前缀的 JSON、CSV、NPZ。JSON 含配置、代码版本、设备、原始输入核验与统计，CSV 为六行汇总。NPZ 可用 `numpy.load(path, allow_pickle=False)` 读取。`measures[窗口, 方法, 指标]` 的标签见 `methods` 和 `columns`，原始时间单位为纳秒。`coverage[块, 补充方法]` 列名见 `fillers`。窗口和块对应的原视频序号在 `video_index` 和 `block_video_index`。主存抽样矩阵按视频和方法排列，−1 表示没有样本。

本机合成检查命令为 `python -B -m unittest discover -s exp/022-module-cost -v`，不加载模型、视频或真实测量记录。
