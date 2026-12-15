# 实验 001 · 锚点周围的空间与时间上下文

目标是在提问之前决定保留哪些视觉 token，测量相同预算下邻域与历史对应位置的增益。模型、资产位置与结果登记见仓库 `doc/`。所有实际运行均在服务器容器内进行。

## 首次配置和运行

在 `/workspace/experiment` 执行。仓库首次克隆地址是 `git@github.com:HelloworldLafeng/video-token.git`。使用服务器上已配置的 GitHub SSH 443 路由。

```bash
cd /workspace/experiment
git pull --ff-only
bash scripts/setup-env.sh
source /opt/conda/etc/profile.d/conda.sh
conda activate /workspace/conda/envs/video-token
EXP=exp/001-anchor-context
LIMIT_VIDEOS=1 bash "$EXP/download.sh" streamingbench
GPU_IDS=0 LIMIT_VIDEOS=1 bash "$EXP/run.sh" streamingbench
```

把 GPU_IDS 改为实际分配的卡。冒烟运行使用一个真实视频及其所有问题。StreamingBench 官方以每 50 个视频一个 ZIP 发布，因此第一次会准备模型和首包的 50 个视频。成功后同一容器执行：

```bash
bash "$EXP/download.sh" streamingbench && GPU_IDS=0 bash "$EXP/run.sh" streamingbench
bash "$EXP/download.sh" ovo-bench && GPU_IDS=0 bash "$EXP/run.sh" ovo-bench
```

`download.sh` 独立下载并解压，最后打印 `Download complete`。`run.sh` 仅使用本地资产，启动 GPU 前会指出缺少的文件。`GPU_IDS=5,6,7` 会按视频分片，每卡一份冻结的 7B 模型。同一修订和参数下重启会跳过已完成的视频结果。只有所有预定视频都有结果才生成对应汇总。切换代码修订或冒烟/完整模式会使用新的运行目录。

## 环境和资产

- 共用前缀为 `/workspace/conda/envs/video-token`。仅初次准备 Python；已经就绪的前缀和 pip 缓存会继续使用。默认从阿里 Conda 通道安装 Python 3.11，可用 `ALI_CONDA_CHANNEL` 指向服务器可访问的阿里通道。
- 若公开阿里 Conda 索引无法访问，脚本优先尝试阿里 Miniconda 安装包，其次使用 Anaconda 官方固定安装包，校验 SHA-256 后在同一前缀离线引导 Python。实验依赖始终从阿里 PyPI 安装。固定 torch 2.4.1、torchvision 0.19.1、Transformers 4.46.3，单卡使用 BF16 和 SDPA。
- 权重、标注、视频、缓存和逐题结果均在 `assets/`。模型与数据源固定到公开修订。模型和托管在 Hugging Face 上的数据默认经 `https://hf-mirror.com` 获取，下载前会打印端点。已有环境拉取代码后可直接重试；如需指定其他端点，可在启动前设置 `HF_ENDPOINT`。OVO 的独立标注来自官方 GitHub 仓库，源视频分卷来自 Hub，只跑 9 类选择题。
- 下载中断后重跑相同的下载命令。StreamingBench 打印已就绪视频数，仅处理有缺失的分包，逐包解压后清理该包；OVO 需要同时容纳源视频分卷和已解压视频，完整准备后清理分卷。
- 模型和 StreamingBench 沿用 Hub 客户端。解析客户端多层异常，HTTP 408、5xx、网络超时和连接中断默认从 10 秒开始重试，等待时间逐次翻倍，最长 5 分钟。遇到 429 时优先遵守 `Retry-After` 或 `RateLimit`，缺少有效提示时从 5 分钟起退避至 30 分钟。默认持续重试临时故障，可设置 `DOWNLOAD_MAX_RETRIES=12` 限制每次请求失败后的重试次数。权限不足、磁盘写满、证书校验失败等需要处理的错误会退出。

## 单独准备 OVO-Bench

服务器上已有仓库和 video-token 环境时执行。只下载与解压，不启动评测。脚本自动激活环境，默认通过 HF-Mirror 匿名访问公开分卷。

```bash
cd /workspace/experiment
git pull --ff-only
unset LIMIT_VIDEOS
nohup bash exp/001-anchor-context/download.sh ovo-bench >>download_ovo.log 2>&1 </dev/null &
echo "PID $!"
tail -n 20 -f download_ovo.log
```

1. 优先复用 SHA-256 匹配的标注文件或 `assets/ovo-annotation.git` 中的锁定版本。若两者均缺失，先尝试 GitHub Raw，网络请求连续失败后通过 Git SSH 获取相同提交。
2. [分卷清单](transfers.py)锁定 [OVO 视频修订](https://huggingface.co/datasets/JoeLeelyf/OVO-Bench/tree/fec29e3385747b5642d995370143ba92d2819bd2)的五个文件大小和 SHA-256。视频文件直接从选定端点的版本 URL 发起 GET，跟随正常下载重定向，省去逐卷 HEAD。下载过程中每分钟显示字节数。重试会重新请求原始 URL。
3. 进程中断后重复同一下载命令，不要清理 `assets/datasets/ovo-bench/.archives/`。脚本读取原 Hub 缓存中的 `.incomplete` 文件长度，以 `Range` 续传。若服务器返回完整文件，先跳过已保留的前缀。若返回的分段位置异常，停止写入并保留已有字节。文件收齐后逐卷校验，不匹配时单独重下该卷一次。
4. 全部分卷校验通过后只解压缺失的视频。单个视频先写临时文件，大小与归档记录一致后再替换。完整准备会在全部视频到位后删除分卷。以最后的 `Download complete: ovo-bench` 为完成标志。

本地合成检查用 `python exp/001-anchor-context/test_download.py -v`，仅访问回环 HTTP 服务并使用临时文件。

## 协议与对照

按显示时间戳在 2 FPS 的固定时钟上选取到达的第一帧，问题只能读取提问时间及以前的样本。按 4 个采样帧分窗；提问落在窗中时只编码当时已到达的部分。每帧经 SigLIP、投影及官方视频池化得到 14×14 个 token。

以所有组共享的无问题提示前缀和当前可见窗口运行一次 Qwen2 预填充。对末层旋转后的 Key 跨 KV 头求均值，在每一帧按行展开的一维顺序计算相邻 Key 差的 L2 范数；首位置为零，分数相同按原序打破平局。保留 32 个锚点。每个窗口含 64 个不同的原始 token 位置。部分窗口也使用相同预算。

| 组 | 其余 32 个位置 |
|---|---|
| A | 继续取 KeyDiff 第 33–64 名 |
| S | 在二维网格中轮流访问各锚点的上下左右邻居，按锚点排名轮换首选方向 |
| T0 | 同一窗口内上一采样帧的同坐标 |
| Tm | 与 T0 相同的历史帧，在半径 2 的窗口内匹配，以 3×3 邻域的平均视觉特征余弦相似度定位并保留中心 token |
| S-shuffle、T0-shuffle、Tm-shuffle | 分别复用对应处理组每帧的非锚点数量；每帧从非锚点位置无放回抽样。固定随机种子，可随机重合 |

各组先去重，不足名额按剩余 KeyDiff 排名补足。报告有效邻居数除以可补充名额；Tm 不加置信度阈值。第一帧没有当前窗口内的历史对应。用于匹配的是投影前视觉特征，用于作答的是选中位置的投影后视觉 embedding。历史只保留最新窗口加最多 63 个通过固定哈希优先级抽样的旧窗，所有组共用窗口集合；每题最多读取 4,096 个视觉位置。按窗、帧和网格原序拼接，再加模型的视频结束向量与提问文本，按紧凑序列统一应用 RoPE。这是保留位置的机制实验，并未复现 MuKV 的三路 KV 检索。

每题使用同一聊天模板、选项和语言模型，在选项字母的下一 token logits 上取最大值。模型和选择器只在回答阶段看到问题的流程中分开调用：选 token 的函数只接收视觉数据。无需新增人工标注。

## 结果、登记与回传

主结果为 A/S/T0/Tm 和三个打乱组的准确率。逐题配对，按视频聚类进行 2,000 次有放回 bootstrap，报告百分点差与 95% 区间。按官方题型分组；StreamingBench 另有官方单帧/多帧字段。单视频运行没有可解释的视频间区间。分组体现题目标签，不能单独证明某道题必需追踪。

详细逐视频记录位于 `assets/runs/001/`；小型可提交汇总在本实验 `results/`。峰值 CUDA allocated 和按视频分钟折算的累计工作时间涵盖七组、解码与问答，属于整次评测开销。另报告各选择器的累计耗时；共享主干计算不计入选择器耗时。打乱组的时间含对应处理组的候选生成。多卡时累计工作时间区别于实际墙钟时间。

两个完整评测都完成后，从仓库根目录提交结果。只完成一个数据集时，传入和提交对应的单个文件：

```bash
EXP=exp/001-anchor-context
bash_log_rev=$(git log -1 --format=%h --abbrev=10 -- scripts/setup-env.sh 'exp/001-anchor-context/*.py' "$EXP/run.sh" "$EXP/requirements.txt")
sb="$EXP/results/streamingbench-full-$bash_log_rev.json"
ovo="$EXP/results/ovo-bench-full-$bash_log_rev.json"
python "$EXP/register.py" "$sb" "$ovo"
git add -- doc/assets.md doc/experiments.md "$sb" "$ovo"
git commit -m "登记实验 001 完整评测结果"
git push origin HEAD
```

## 可选匹配诊断

在主模型已准备、环境已激活时执行 `python exp/001-anchor-context/diagnose_tracks.py`。直接复用 Tm 匹配器，对公开 TAP-Vid-DAVIS 中前后均可见的点比较 T0 与 Tm，统计距标注坐标不超过一个网格单位的比例。按数据序列的 24 FPS 假设抽到 2 FPS，可用 `--source-fps` 指定。输出独立汇总；主评测不依赖该诊断。
