# 实验 012　Recent-3 E 独立测速

测量带帧间换行的 E 在独立运行时的真实开销。加载一个冻结的 OneVision 7B，每个视频只回放一次，每道题只做一次 E 答题前向。D、F、G 和四个外部方法均不运行。服务器实测值将替代过去用 D 和共享读出差值推算的 E 时间。

## 一键执行

已有服务器仓库时直接执行

```bash
cd /workspace/experiment && git pull --ff-only && GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 bash exp/012-e-timing/start.sh
```

首次克隆或更新可以使用同一段命令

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
  bash exp/012-e-timing/start.sh
)
```

按实际分配的 GPU 范围设置列表。只允许 5、6、7 时将 EXTRA_GPU_IDS 设置为空串。脚本清除 LIMIT_VIDEOS，后台运行公共环境配置、激活 video-token、检查已有资产、运行全量、核验、生成表格及自动提交推送。缺少模型或视频时调用 001 下载脚本，显式 HF_ENDPOINT 优先于 scripts/hf-endpoint。无需额外基线模型或外部方法源码。推送仅涉及两张登记表与本次 JSON、CSV。运行前保持暂存区和两张登记表无关改动为空。

### 查看进度与恢复

```bash
cd /workspace/experiment
tail -f 012.log
# Ctrl+C 退出 tail 不会结束后台任务
bash exp/012-e-timing/run.sh status
```

状态显示通过核验的视频数、问答数、异常数和各工作卡进度。日志末尾出现 `012 submitted` 表示推送完成。每卡日志、锁和逐视频明细位于 `assets/runs/012/ovo-rt-bt-full-fps0.5-E-代码前十位/`。版本取最后修改本实验入口及其依赖文件的提交。仅登记结果不会改变该版本。

中断后在同版本下重启即可跳过已完成视频。如已完成推理但未提交，在前一进程退出后执行以下命令，无需 GPU 重跑。

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
bash exp/012-e-timing/run.sh submit
```

如果服务器已经创建结果提交，仅 Git 推送失败，恢复网络后可直接 `git push origin HEAD`。

### 可选的分步入口

```bash
cd /workspace/experiment
bash scripts/setup-env.sh
bash exp/012-e-timing/run.sh devices
bash exp/012-e-timing/run.sh prepare
GPU_IDS=5 EXTRA_GPU_IDS="" LIMIT_VIDEOS=1 bash exp/012-e-timing/run.sh run
unset LIMIT_VIDEOS
GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 bash exp/012-e-timing/run.sh run
bash exp/012-e-timing/run.sh submit
```

限量运行只写入 assets，禁止提交。`run` 运行并汇总，`report` 仅重新汇总，`register` 另更新登记表，`submit` 复核并提交推送。`run-submit` 一次执行完整流程。可用 `python -m unittest discover -s exp/012-e-timing -v` 执行合成测试。

## 方法与计时

- 采用 [009](../009-d-timing/README.md) 的 FP16、0.5 FPS、每 16 个采样帧批量写入、种子 42 和 [007 的原始视频回放](../007-ovo-baselines/stream.py)。保留 512 个视频、1,468 个 RT/BT 问题的原始提问时刻。每张 A100 至多一个工作进程，沿用 009 的显存及利用率检查、预热、CUDA 同步和计时起止点。同一批预选的 128 个视频优先交给空闲卡。未成功完成的视频自动再调度一轮。
- [E 的实现](backend012.py) 沿用 Recent-3 D 的视觉记忆、通用系统提示和无 `image_newline` 配置。复用 [010 的帧号恢复及插入顺序](../010-temporal-cues/cues.py)。对去重后的非空采样帧，每相邻两帧间只插入一个普通 LF 文本 embedding（ID 198）。首尾无额外标记。无需时间标签和梯度记忆。
- 刷新后读出包括取出记忆、帧边界定位、提示构造、换行组装、搬运和候选字母决策。完整响应还包括问题到达时的未满批次刷新。刷新计入写入，计算模型总耗时时只加一次刷新后的读出。解码采样单列。完整写入包含预处理、视觉编码、投影和记忆维护。E 写入时不调用语言模型，压缩耗时和投影后写入相同。
- 模型加载及预热排除在测量外。不同视频的进程时间相加后按原始视频前缀分钟数归一化。多卡本轮实际等待时间单独记在日志。输出完整样本、预选子集、空闲及共享卡、各 GPU 的独立统计。跨轮速度仍受服务器负载影响。

## 对照与输出

[结果汇总](results012.py) 读取 007 的 ReKV、HERMES、MuKV、Ours 和 Recent-3 A，009 的 D，以及 011 的 FluxMem 同骨干移植版。010 只提供 E 的逐题核对依据。全量 JSON 和 CSV 保存在本目录 results 下。加速比均为对照耗时除以 E 耗时，大于 1 表示 E 更快。CSV 覆盖压缩、投影后写入、完整写入、刷新后读出、选项响应 P50 和 P95、写入与读出合计、含解码端到端。ReKV 无独立压缩时间，对应列留空。

每轮按题号比较 010 E 预测，保留差异题号。全量核对历史采样帧数、E 的换行数和视觉序列长度。若 010 逐视频文件齐全，进一步核对 PTS 摘要、视觉位置摘要及帧边界数。预测差异会在日志和登记中说明，始终报告本轮实际预测。

历史独立测量的逐视频文件齐全时核对输入和耗时，并复用 009 的按视频配对重采样 2,000 次，报告压缩、投影后写入、完整写入、端到端的配对区间和固定子集结果。旧明细缺失时保留已提交的汇总对照，配对状态标为 false。硬件型号或工作量不匹配时不计算对应比值。JSON 保留本轮按题预测、视觉与标记 token 数、逐视频计时、分项与峰值显存。
