# 实验 014　全量验证 AUTO-8 并统一测速

先独立验证默认解码与 AUTO-8 是否生成完全相同的模型输入。只有全部 512 个视频通过，才在同一轮分别计时 ReKV、HERMES、MuKV、FluxMem 和 Ours。Ours 固定为 012 的 Recent-3 E。所有主对照的速度均使用 014 新实测值。原版 Ours 和 A/B/C/D/F/G 都不运行。

## 服务器一键运行

已有仓库可直接执行

```bash
cd /workspace/experiment && git pull --ff-only && GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 VERIFY_WORKERS=8 MAX_GPUS=4 bash exp/014-auto8/start.sh
```

首次克隆或更新也可以使用同一段命令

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
  bash exp/014-auto8/start.sh
)
```

GPU 列表按实际分配设置。只准使用 5、6、7 时将 EXTRA_GPU_IDS 设为空串。入口清除旧的 LIMIT_VIDEOS、METHODS 和 FPS 变量，后台配置、激活公共 video-token 环境、准备缺少的资产和 logzero、执行全量校验、测速、生成汇总、登记并推送。模型与视频复用 001 的缓存和下载入口，显式 HF_ENDPOINT 优先于 scripts/hf-endpoint。三套 KV 方法和 FluxMem 复用 007 和 011 经 SHA-256 核验的源码。无需下载 Qwen2.5-VL 或额外安装硬解包。

### 进度和恢复

```bash
cd /workspace/experiment
tail -f 014.log
# Ctrl+C 只退出 tail
bash exp/014-auto8/run.sh status
```

状态第一行为通过检查的视频数量，随后列出每个方法的逐视频断点数和异常数。前半段为纯 CPU 解码校验，GPU 没有推理任务是正常情况。`014 validation passed` 表示通过校验。`014 submitted` 表示 Git 推送完成。后台 PID 和总日志路径在启动时打印。

运行目录为 `assets/runs/014/ovo-rt-bt-full-fps0.5-auto8-代码前十位/`。代码版本来自最近一次修改运行入口及其依赖的提交，不随仅登记结果的提交改变。验证文件在 verified/，每个方法的结果和异常文件在对应子目录，GPU 日志是该目录上一级的 方法-gpu-编号.log。Ours 沿用内部键 ours_recent3，配置明确为 E。

- 校验失败时先查看 verified/*.error，其中包括视频编号以及首个差异。程序不会切回默认解码凑齐结果。修复原因后在同一版本重新启动，已通过且源文件仍匹配的校验可以复用。
- GPU 进程中断时保留已完成视频。未完成的部分自动尝试再分配一次。任务退出后可原命令续跑。验证记录会绑定软件版本、源视频大小和修改时间。若实际输入内容变化，旧测速的输入摘要不匹配时拒绝混合汇总。
- 仅回传失败且尚未提交时，退出旧进程后执行 `bash exp/014-auto8/run.sh submit`。若已经提交，仅远端推送失败，网络或分支问题解决后执行 `git push origin HEAD`。提交仅包含两张登记表、本次 JSON 和 CSV，运行前保持暂存区和登记表没有无关改动。

### 可选的分步入口

```bash
cd /workspace/experiment
bash scripts/setup-env.sh
bash exp/014-auto8/run.sh devices
bash exp/014-auto8/run.sh prepare
VERIFY_WORKERS=8 bash exp/014-auto8/run.sh verify
GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 MAX_GPUS=4 bash exp/014-auto8/run.sh run
bash exp/014-auto8/run.sh submit
```

`verify` 只验证。`run` 自动检查或完成验证后执行五个方法并汇总。`report` 只核验现有明细和重建汇总，`register` 另写入登记表，`submit` 复核、登记、提交并推送。`run-submit` 连续执行全流程。无需另跑 013 或手动切换阶段。

## 全量校验

- 公共 PyAV 13.1.0，按 007 原版和 013 的 CPU AUTO-8 分别从原文件起点顺序解码到最后提问时间。按真实 PTS 归零，0.5 FPS 每个采样刻度取首个已到达帧。每条视频只在两条路径都通过时保存验证断点。不使用 013 子集结论代替全量比对。
- 顺序比较每帧的时间戳、宽高和 RGB 字节 SHA-256，并逐题比较帧数、末帧 PTS 与前缀摘要。与 012 已提交的逐视频帧数核对。若服务器保存有 012 的逐题明细，另核对原始前缀。缺少旧明细时仍需通过本轮两种解码的逐帧逐题比对。
- 必须覆盖 512 个视频、71,688 个采样帧和 1,468 个问题。验证使用 CPU 多进程并行，首选设置 8 个进程，每个进程同一时刻只验证一个视频。各 GPU 工作进程和最终汇总还会分别读取全部验证记录。测量阶段按相同的解码代码重新读取原视频，核对其文件状态、解码设置和逐题前缀。没有向模型提供预缓存帧，也没有将像素哈希计入测速。

## 五方法统一计时

1. 锁定 007 的 ReKV、HERMES、MuKV 适配器，011 的 FluxMem OneVision 移植版，以及 012 的 TimedE。模型均为冻结的 LLaVA-OneVision Qwen2 7B OV，FP16、种子 42、16 个采样帧一批写入。保留各方法的原始记忆与检索策略，每题只使用可见前缀，按合法选项字母打分。
2. 每次只跑一个方法，每张 A100 一个独立进程，隔离外部代码的导入和补丁。所有方法使用相同资源策略。按 009 的两次设备检查与可见卡限制，优先空闲卡，要求利用率至多 25%、至少 29 GiB 空闲以覆盖长上下文。每次装载前再检查。每轮最多 MAX_GPUS 张卡，默认 4，并按可用 CPU 核数限制并发。保留 009 的固定 128 视频子集，优先在空闲卡测量，记录实际设备和占用类别。
3. 统一预热 16 个合成帧和一道问题。使用 007 同步回放和 009 解码计时器。正式计时含解码、采样、转图、初始化、预处理、视觉编码、投影、记忆写入和回答，不含加载、预热、校验或写结果。逐题响应涵盖未满批次刷新和读出，写入加读出只计算一次刷新。
4. CSV 五行均为本轮测量。所有加速比为对照耗时除以 Ours 耗时。八种口径依次为压缩、投影后写入、完整写入、刷新后读出、响应 P50、响应 P95、写入加读出、端到端。ReKV 无单独压缩时间，留空。独立报告实际解码时间，不能将投影后写入和压缩分项相加。
5. JSON 包含验证摘要、各方法逐题预测、九项任务成绩、分项计时、GPU 信息、逐视频统计及固定子集结果。按视频配对重采样 2,000 次，计算与 Ours 的速度和准确率区间。历史结果只用于对比改动前后的耗时和预测变化。007 逐题记录缺失时保留历史汇总，不重跑旧解码的模型。模型每次执行的浮点结果可能有细微差别，预测差异如实记录。
6. 本机合成测试可用 `python -m unittest discover -s exp/014-auto8 -v`。真实解码校验与模型测量由服务器执行。
