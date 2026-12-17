# 实验 013　OVO-Bench 视频解码与采样测速

本轮仅运行视频输入链路。无需模型权重，不导入 Torch 或 Transformers，不执行视觉塔和语言模型，不改变 007–012 的解码流程。结果只描述该子集的输入处理速度，不能直接代替模型端到端加速比。

## 服务器一键运行

已有仓库可直接执行

```bash
cd /workspace/experiment && git pull --ff-only && GPU_IDS=5,6,7,0,1,2,3,4 bash exp/013-decode/start.sh
```

首次克隆或更新可用同一段命令

```bash
(
  set -e
  cd /workspace
  if [ ! -d experiment/.git ]; then
    git clone git@github.com:HelloworldLafeng/video-token.git experiment
  fi
  cd experiment
  git pull --ff-only
  GPU_IDS=5,6,7,0,1,2,3,4 bash exp/013-decode/start.sh
)
```

GPU_IDS 是允许列表，按实际分配范围调整。所有任务串行，NVDEC 最多使用其中一张卡。默认列表为 5、6、7。后台执行公共环境配置、激活 video-token、准备选中数据、运行、汇总、登记和回传。start.sh 清除 LIMIT_VIDEOS。推送只涉及两张登记表和 results 下的 JSON、CSV，开始前请保持暂存区和登记表没有其他改动。

原视频及标注沿用 012。缺失时复用 001 的校验、分卷下载和断点续传，使用显式 HF_ENDPOINT 或 scripts/hf-endpoint。源视频来自分卷 tar，首次准备可能需要下载所有原始分卷，但只提取本轮所缺视频。无需运行 001 的模型下载入口。

### 日志与恢复

```bash
cd /workspace/experiment
tail -f 013.log
# Ctrl+C 退出 tail 后可查看已完成的视频数
bash exp/013-decode/run.sh status
```

日志内每次测量显示视频编号、轮次、后端、是否一致和耗时。状态按已完整保存的视频计数，errors 和 mismatch 按试次计数。看到 `013 submitted` 表示结果已推送，仍需查看 nvdec 的覆盖情况。若所有候选都不可用，原版仍作为参考保留，不把异常当成零耗时。

运行目录为 `assets/runs/013/ovo-panel-fps0.5-main-代码前十位/`。同一代码和 RUN_TAG 下重新启动会按视频续跑，使用原来记录的硬件设置。更改设备或修复驱动后要重新测量，可用不同的 RUN_TAG，例如 `RUN_TAG=retry1 GPU_IDS=5 bash exp/013-decode/start.sh`。不覆盖之前的结果。如果仅回传失败，待旧任务结束后运行 `bash exp/013-decode/run.sh submit`。若本地结果提交成功但推送失败，则恢复网络后执行 `git push origin HEAD`。

### 分步命令（可选）

```bash
cd /workspace/experiment
bash scripts/setup-env.sh
GPU_IDS=5 bash exp/013-decode/run.sh prepare
GPU_IDS=5 LIMIT_VIDEOS=1 bash exp/013-decode/run.sh run
unset LIMIT_VIDEOS
GPU_IDS=5,6,7 bash exp/013-decode/run.sh run
bash exp/013-decode/run.sh submit
```

`prepare` 检查资产、设备和可选依赖，实际硬件解码能力要以各视频的结果为准。`run` 测速并汇总，`report` 只重建报告，`register` 同时登记，`submit` 核验并提交推送。`run-submit` 连续执行完整流程。限量模式使用独立目录，不能提交。若只需要 CPU 对照，设置 `NVDEC=0`。

## 固定样本与方法

[样本选择](plan013.py)在 012 的每个指定来源内按采样帧数、视频编号排序，取等分区间中点。AutoEvalMetaData 与 Ego4D 各 6 个，youcook2 两个，YouTube_Games 和 star 各一个。前两个来源占 012 解码总时间约 84.87%。样本共 16 个原视频、48 个问题、约 84.69 分钟原始前缀，期望 2,550 个采样帧。按来源有意抽样，不外推至全量数据集。

| 运行名 | 方案 |
|---|---|
| default | 公共 PyAV 13.1.0，直接调用 007 的 decode 和 sample。保持原库线程默认值，不假定它是单线程 |
| auto2 / auto4 / auto8 | 同一版本，设置 AUTO 线程策略，分别请求 2、4、8 个解码线程。记录上下文报告的设置 |
| nvdec | 独立进程使用 PyAV 16.0.1 的 CUDA 硬件上下文。关闭软件回退，检查所选视频流的 is_hwaccel。解码时间包含解码器返回主机帧所需传输 |

参考 [PyAV 线程说明](https://pyav.org/docs/stable/cookbook/basics.html#threading)、[16.0.1 的硬件解码和回传实现](https://github.com/PyAV-Org/PyAV/blob/v16.0.1/av/video/codeccontext.pyx)。硬解需要能访问 NVIDIA 驱动及视频解码库。启动时按 GPU_IDS 和可见性筛选，至少 2 GiB 空闲且利用率不超过 25%，优先低利用率和高空闲显存。可选 PyAV wheel 从阿里云装至 `assets/runs/013/deps/`，只在 NVDEC 子进程引入，不替换公共环境。硬解和基准的解码库版本不同，比较的是可部署的整条解码路径。缺卡、依赖不支持等原因记为跳过。编解码器不兼容、进程异常及超时按试次登记，CPU 路径继续执行。

## 公平性、检查与计时

1. 每个视频先用 007 原版完整回放一次，预热文件缓存并生成参考序列。压测中每种方法每个视频执行两次。第一轮按视频轮转顺序，第二轮反向。一次只跑一条流，不叠加多进程吞吐。每次测量独立进程，预先解一次首帧，正式计时再重新打开输入。
2. 每个方案均从原视频开头顺序解码，按真实 PTS 和流起点归零，到最后一次提问为止，严格复用 [007 sample](../007-ovo-baselines/stream.py) 的 0.5 FPS 规则。变帧率和时间戳空洞不补帧。每题只计入时间不晚于问题的采样帧，前缀摘要使用 007 的双精度小端字节序。012 在服务器有逐视频记录时逐题核对 ID、提问时间、帧数、最后时间和摘要，缺少时明确标记仅恢复了历史帧数。012 未保存像素，像素基准来自本次重新运行的原始解码器。
3. 每轮逐帧检查数量、顺序、精确时间戳、宽高和 RGB 字节 SHA-256，再核对逐题可见前缀。NVDEC 返回 NV12/P010 且源格式匹配时，先还原平面布局，再执行原本的 `to_image().convert("RGB")`。即使只差一个像素也不通过。基准与历史输入不符或自身无法复现时停止并报错。
4. 解码与采样计时对齐 012，累计调用 `next(sample(...))` 的墙钟耗时，包含重新开文件、解复用、解码、采样及迭代结束。RGB 整理另计，二者相加为拿到模型输入图像的成本。核验哈希、写文件、进程启动及首帧预热不计入。属于串行回放的吞吐测试，不度量实时输入时的首帧等待或与模型重叠后的收益。
5. 每视频先对两轮耗时求均值，再用相同视频的基准累计时间除以候选累计时间。大于 1 表示加速。分开报告解码采样、RGB、合计和两轮各自的输入加速比。按视频配对重采样 2,000 次，给出 95% 区间。只有所有视频两轮均完全一致的方案才在 CSV 中列出正式速度并参与最快输入路径比较。若只有部分成功，JSON 的 matched_only 仅表示严格通过子集。若时间和尺寸相同但像素不同，diagnostic_not_rgb_exact 只供排查，不得用于等价结论。
6. 逐帧摘要保存在服务器本地，Git 仅提交配置、覆盖率、分项耗时、每个视频的试次结果及异常摘要。最小实测时间只说明本次样本表现，接入全量评测前仍需核对其余视频。013 不修改既有方法。

可在公共环境执行 `python -m unittest discover -s exp/013-decode -v`。合成测试包含非零流起点、时间戳跳跃、问题边界、RGB 不同、设备不可见、部分失败及断点续跑。
