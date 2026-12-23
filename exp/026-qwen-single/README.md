# 026　逐帧 VASTER 的 OVO-Bench 全量测量

只在 Qwen2.5-VL-7B-Instruct 上运行一次逐帧 VASTER，测准确率、处理时间与峰值显存。沿用 [025 的 single_vaster](../025-epm-audit/README.md) 表示与选点规则，将其改为独立增量执行。[024 双帧结果](../024-qwen-ovo/results/ovo-rt-bt-qwen25-fps0.5-d444e62a3c.csv)保留作跨轮参照。本轮不运行双帧、全网格、HERMES 或 FluxMem。

## 在服务器启动

首次克隆和已有仓库均可执行。按实际分配设置 GPU。如果只允许使用 5、6、7 号卡，请设置 `EXTRA_GPU_IDS=`。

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
    export VERIFY_WORKERS=8
    bash exp/026-qwen-single/start.sh
)
```

入口立即返回 PID。后台复用公共 video-token 环境和 024 的隔离依赖，按锁定摘要检查已有 Qwen 分片与 OVO 视频，缺失时调用原下载入口。默认从 `scripts/hf-endpoint` 读取镜像，允许显式指定 `HF_ENDPOINT`。不需要 MLVU、StreamingBench 或 OneVision 权重。优先复用 014 或 024 的解码校验，缺少或过期时在 026 下重建，并核对 014 的输入摘要。运行时保持两张登记表和暂存区无无关改动。

```bash
cd /workspace/experiment
bash exp/026-qwen-single/run.sh status
tail -n 40 -f 026.log
```

Ctrl+C 仅退出日志跟踪。完成标记为 `026 submitted`。每卡日志、逐视频断点和错误记录保存在 `assets/runs/026/ovo-rt-bt-qwen25-single-<代码前十位>/`。同版本执行相同命令可续跑。若仅结果回传失败，执行 `bash exp/026-qwen-single/run.sh submit`。也可分步使用 `prepare`、`run`、`report` 和 `run-submit`。

## 运行边界

- 原 OVO-Bench RT/BT 共 512 段视频、1,468 道题，保留原顺序、时间戳和可见前缀。固定 0.5 FPS、AUTO-8、FP16、SDPA、种子 42、16 帧写入批次。完整评测从视频开始到最后一个问题共 71,688 帧，逐题只执行一次选项读出。
- 025 使用共享视觉前端并保留全部投影，适合诊断。026 直接调用 Qwen 单图处理器，按 025 的方式一次最多处理 8 张 392×392 图像。处理器将单张图像填充到自身的两个时间槽，每个真实采样帧独立得到一个 14×14 网格。总计 14,050,848 个投影位置。没有重用诊断特征或按题重算整个前缀。
- 合并前同一 2×2 块的特征取均值，恢复空间行序并归一化。每四个采样帧提交 32 个 Anchor 和 32 个 Sweep 位置，最多 64 窗。未满窗只在时间戳副本上预览。保存最近三个完整采样帧并去重。跨批只保留选择状态、受限窗口和必要的尾帧。三维位置按原采样帧编号计算，时间步长为 4，文本起点依据未删减网格序列，启动时与 Qwen 原生位置函数核对。
- 沿用 024 的设备准入、同步计时和合成预热。先按视频清空上次状态并重置峰值计数。端到端包含解码、采样、转图、预处理、视觉编码、维护记忆和选项决策，排除模型装载、预热、校验和写结果。响应包含提问触发的刷新和读出。刷新已计入写入，端到端不重复加。记录实际设备占用和固定的 128 视频复核子集。
- 全部结果直接从 026 的新记录汇总。计时外另行核对 [025 已存的 389 个重叠前缀](../025-epm-audit/results/ovo-epm-qwen-grid-check-1aac1acd93.json)的稀疏位置摘要、输入长度、选项分数及预测。差异题号保留在 `check_025` 中，不据此筛选题目或替换成绩。出现差异先核对数值与实现再解释结果。

## 输出

只提交两份登记表、本目录 `results/` 下的单行 CSV 和 JSON。CSV 报告九项任务准确率、RT、BT、两类均分、写入吞吐量、刷新和读出时间、响应均值与 P50/P95、每分钟视频的写入及端到端时间、单卡峰值已分配显存（GiB）。JSON 保留配置、输入验证、逐视频和逐题记录及复核结果。汇总键为 `table.single_vaster`。024 和 026 的视觉工作量、近期覆盖及运行时设备负载可能不同，跨轮比较时须一并说明。

离线检查使用 `python -B -m unittest discover -s exp/026-qwen-single -v`。用合成特征在原提问边界逐项比较增量实现与 025 的从头重建，不需要模型或 GPU。
