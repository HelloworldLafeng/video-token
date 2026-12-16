# 实验 011　FluxMem 同骨干移植对照

只运行 **FluxMem (OneVision port)**，评估在 007/009 的同一视频流上，三级视觉记忆的准确率、持续写入和问后读出成本。已有方法不加载模型、不重跑。无训练、无 E+G、无提问频率改动。

## 启动

已有服务器仓库时执行

```bash
cd /workspace/experiment && git pull --ff-only && GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 bash exp/011-fluxmem/start.sh
```

首次克隆和后续更新也可以使用同一段命令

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
  bash exp/011-fluxmem/start.sh
)
```

按实际分配的卡设置列表。只允许 5、6、7 时设置 `GPU_IDS=5,6,7 EXTRA_GPU_IDS=""`。入口后台配置并激活 `video-token`，复用现有模型、视频和标注，必要时调用 001 下载脚本。使用显式 HF_ENDPOINT 或 scripts/hf-endpoint。无需下载 Qwen2.5-VL 权重。首次运行从 GitHub 获取两份已锁定的官方文件，raw 请求失败时自动尝试 Git SSH 和 HTTPS。只加载通过 SHA-256 校验的源码。

`start.sh` 清除 LIMIT_VIDEOS，执行全量评测、汇总、登记及回传。日志追加至仓库根目录的 `011.log`。运行前保留干净的 Git 暂存区及两张登记表。

```bash
cd /workspace/experiment
tail -f 011.log
# 在另一个终端中查看，或用 Ctrl+C 退出 tail 后再查看
bash exp/011-fluxmem/run.sh status
```

状态显示已核验的视频数、回答数、错误数和工作卡。最后出现 `011 submitted` 表示自动推送成功。逐视频 JSON、错误堆栈和每张卡的日志均保存在 `assets/runs/011/ovo-rt-bt-full-fps0.5-fluxmem-ov-代码前十位/`。目录名中的版本来自最近修改入口及其依赖文件的提交，不随仅登记结果的提交改变。

同一版本中断后重复启动可复用已完成的视频。若已跑完但提交失败，可在前一进程退出后单独执行 `bash exp/011-fluxmem/run.sh submit`。若已经在服务器本地提交，仅推送失败，解决网络或分支问题后直接 `git push origin HEAD`。不会强制覆盖远端分支。

### 可选的分步运行

```bash
cd /workspace/experiment
bash scripts/setup-env.sh
bash exp/011-fluxmem/run.sh devices
bash exp/011-fluxmem/run.sh prepare
GPU_IDS=5 EXTRA_GPU_IDS="" LIMIT_VIDEOS=1 bash exp/011-fluxmem/run.sh run
unset LIMIT_VIDEOS
GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 bash exp/011-fluxmem/run.sh run
bash exp/011-fluxmem/run.sh submit
```

`run` 自动准备依赖资产并汇总，不提交。`report` 只读逐视频结果重建 JSON 和 CSV。`register` 另更新登记表。`submit` 复核并只提交两张登记表、011 的结果 JSON 和 CSV。限量模式只写 assets，不能提交。自动启动与分步运行任选其一。

## 对照边界

参考 [FluxMem 论文](https://arxiv.org/abs/2603.02096)、[官方 OVO 脚本](https://github.com/ShareLab-SII/FluxMem/blob/6fdbf65b6f2af1a94ca41d542be5be86a565d338/evaluation/ovobench/ovobench.sh)与[记忆实现](https://github.com/ShareLab-SII/FluxMem/blob/6fdbf65b6f2af1a94ca41d542be5be86a565d338/models/qwen2-5-vl/src/qwen2_5_vl_fluxmem/fluxmem.py)。源码版本和哈希见 [upstream.json](upstream.json)。

| 项目 | 官方 OVO 脚本 | 011 统一协议 |
|---|---|---|
| 骨干 | Qwen2.5-VL-7B-Instruct | 冻结 LLaVA-OneVision Qwen2 7B OV，FP16、SDPA |
| 输入 | 按题读取片段，1 FPS、最近 256 秒、至多 256 帧 | 原始视频仅回放一次，0.5 FPS，全程因果前缀；每 16 帧写入，提问先刷新未满批次 |
| 时间网格 | 两帧一个时空网格 | 每个采样帧一个投影后 14×14 网格，temporal_patch_size=1 |
| 记忆 | 短期 8 帧、中期 64 帧 | 保留相同的采样帧数，分别为 8 和 64 个网格，不另扣视觉预算 |
| 位置和作答 | Qwen 多维位置编码和生成 | OneVision 连续一维位置，复用 D 的系统提示，无 image_newline，每题一次合法选项打分 |
| 范围 | 官方包含主动响应 | 512 个视频、1,468 题，仅 RT 和 BT，沿用 007 的原始时间戳和选项顺序 |

该移植将“帧”定义为实际采样帧，时间覆盖长度与官方配置不同。保留所有已写入前缀中的长期聚类结果，无按题重编码、重压缩或静默截断。长视频可能产生较长的读出序列，结果记录最大输入和分层长度。不能将 011 称为复现论文原表的绝对分数。

### 实现和核验

[增量记忆](memory011.py)直接调用官方的 3×3 邻域相似度、相邻帧剪枝与长期聚类函数。每帧到达时记录相对前帧的距离。短期溢出后只用已到达的相邻帧和 Otsu 判定，保留官方 0.8 高相似度直接丢弃规则。中期超限时仅处理最老一帧，保留对应锚点的聚类均值。零保留帧也占用中期时间跨度。提问不修改记忆，不提前使用未来帧。没有加载 Qwen 模型、我方位置选择器或其他对照模型。

合成测试比较上述增量实现与同配置下官方 `process_memory_streaming` 的保留位置和输出向量，覆盖 FP16/FP32、空保留帧、跨块写入、中长期转换、重复读出。准备好源码并激活环境后可选运行

```bash
python -m unittest discover -s exp/011-fluxmem -v
```

也可用 `FLUXMEM_TEST_SOURCE` 指向存放两份官方原始文件的目录，仅供测试。缺少源码或 Torch 时对应测试跳过。

### 计时与结果

- 复用 009 的双次 A100 检查、可见卡限制、每卡单进程及固定 128 个视频子集。候选卡需两次至少空闲 21 GiB 且利用率不超过 25%。优先将固定子集交给空闲卡。复查主机内存和显存，分配器上限为空闲卡 60 GiB、共享卡 26 GiB，另留至少 2 GiB。若某进程退出，未完成视频自动再调度一轮。
- 模型加载和预热不计时。沿用 [007 回放](../007-ovo-baselines/stream.py) 和 [009 分项](../009-d-timing/metrics.py)。压缩含投影后全部记忆维护，写入还含图像预处理、视觉编码及投影。回答先刷新未满批次再读出，刷新已包含在写入中。独立列出读出、选项响应 P50/P95、解码、端到端秒/分钟和峰值显存。累计进程时间与多卡实际等待时间分别记录在汇总和日志。
- 结果 JSON 保存配置、九项成绩、两类均分、按题号预测、分层 token 数、逐视频计时、分设备及固定子集统计。与 009 检查逐视频采样帧数。若 009 逐视频文件齐全，再检查每题的 PTS 前缀摘要、时间及答案，按视频配对重采样 2,000 次。缺失时只比较历史汇总，配对状态明确记录。对照耗时除以 FluxMem 耗时大于 1 表示 FluxMem 更快，仅比较相同 GPU 型号，跨轮负载可能不同。
- CSV 复用既有 ReKV、HERMES、MuKV、Recent-3 D 和 E 的成绩。E 没有独立耗时，相关列留空。以上对照均不重新执行。
