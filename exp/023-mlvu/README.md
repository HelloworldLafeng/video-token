# 实验 023　MLVU-Dev 的稀疏历史与近期补齐

在长视频结尾，已经看到最后三个完整采样帧时，加入稀疏历史能帮助回答哪些问题？已有稀疏历史时，补齐最后三帧又有什么影响？仅做下列三组，先作为内部记录。022 是否入文待定。

| 组别 | 读取的稀疏位置 | 额外补齐的采样帧 |
|---|---|---|
| `full` 完整 VASTER | 每四帧 32 个 Anchor + 32 个 Sweep，最多 64 窗 | 最近三帧，去掉与稀疏位置的重叠 |
| `recent3` 仅最近三帧 | 无 | 最近三帧，最多 588 个位置 |
| `sparse` 仅稀疏 VASTER | 与完整组相同的一套稀疏位置，最多 4,096 个 | 无，保留正常选中的近期位置 |

## 计分与输入

使用[官方开发集](https://huggingface.co/datasets/MLVU/MVLU)的七项选择题，锁定版本 `06ddc388aa34746b3abba77972b7a7dfd977f7a3`。开发集仓库名为 `MLVU/MVLU`。按[官方示例](https://github.com/JUNJIE99/MLVU/blob/main/evaluation/multiple_choice_evaluation/choice_bench.py)读取视频、问题、原始候选项及正确答案，题号为任务名和原 JSON 从零开始的行号。先逐字匹配答案，必要时清除首尾空白再匹配。多个命中按官方示例取末项并标记，无法匹配则停止。核验全部七份标注后才开始获取视频。

锁定版本共 2,174 题，A 批 820 题，B 批 1,354 题。服务器检查发现 3 题存在空选项，其中 2 题的正确答案也为空字符串。保留原题、四个选项字母和原计分分母，不填占位文本。另有 5 题在去掉首尾空白后可匹配多个候选项，判分仍优先使用未经处理的原文匹配。逐题归档记录空选项字母 `blank_options` 与去除首尾空白后的多重匹配标志 `duplicate_answer`，供复查，三组使用相同提示和标签。

题干为空、必要字段缺失、所有候选项都为空、答案无法匹配或视频不在清单中时，预检汇总问题并停止，不会跳题后继续评测。已缓存七份标注时，运行 `bash exp/023-mlvu/run.sh status` 即可离线核对题量和特殊标注，无需令牌。

沿用 014 的 OneVision Qwen2 7B OV、FP16、AUTO-8、0.5 FPS、16 帧写入批次、种子 42。每个视频从头顺序解码到结束，保留真实采样时间。每种视频内容按 SHA-256 只写入一次，用 `MLVU/<sha256>` 作为 001、006 的稳定采样键。相同视频关联的所有题都保留，按原标注顺序独立作答，不把问题、选项和标签传给写入模块。一个视频末尾不足四帧时按 014 处理未满窗。不足三帧时读取所有已到达帧。

三组共享解码、视觉编码和投影。仅最近三帧从完整投影网格直接读取，不读任何 Anchor 或 Sweep 向量。仅稀疏组允许最后一帧的入选数为零。三组共用 012 的 E 读出模板和选项字母打分规则，非空帧间插入一个 LF。按题轮换作答先后顺序，不复用语言模型缓存。三组输入长度随所读内容改变。本实验只解释准确率及输入变化，不比较三个独立部署系统的速度。

按[七个任务等权](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/mlvu/utils.py)计算主指标。另报每个任务和全部题目合计的得分、答对数、平均视觉位置数。两项预定比较均为完整组减去相应对照，统计同题改对和改错数。第一批只报告分项，最终直接从七项分数计算均值。这里采用项目的提示模板、采样及字母打分，主要用于同模型内部比较。

## 服务器入口

### 可选，单独释放旧的 StreamingBench 原视频

在 `/workspace/experiment` 使用。请在没有 001–006、016、017 任务读取原视频时执行。第一条 Python 命令预览，第二条才实际删除。仅处理 `assets/datasets/streamingbench/videos/sample_1/video.mp4` 至 `sample_500/video.mp4` 中存在的文件。会检查固定目录、标注和路径，不递归清理。保留 CSV、模型、OVO-Bench、所有运行记录和其他文件。023 本身不会清理 StreamingBench。

```bash
cd /workspace/experiment && git pull --ff-only
python exp/023-mlvu/release-streamingbench.py
python exp/023-mlvu/release-streamingbench.py --delete-videos
df -h /workspace
```

需要重跑时，使用 `unset LIMIT_VIDEOS HF_HUB_OFFLINE TRANSFORMERS_OFFLINE` 再执行 `bash exp/001-anchor-context/download.sh streamingbench`，需预留下载和解压空间。

### 分批运行

先在[数据页](https://huggingface.co/datasets/MLVU/MVLU)登录并确认使用条款，使用具有该仓库读取权限的 HF 账号。初次克隆和已有仓库均可执行下面的命令。只指定获分配的 GPU。仅能用 5、6、7 号卡时，设置 `EXTRA_GPU_IDS=`。公共环境不存在时自动调用 `scripts/setup-env.sh`，已配置机器直接激活原环境。缺少模型时仅准备模型。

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
  HF_ENDPOINT=https://huggingface.co bash exp/023-mlvu/start.sh --release-a
)
```

启动器在官方端点优先复用 HF 登录。没有登录时会在当前终端隐藏输入只读令牌，然后立即返回后台 PID。令牌不要粘贴到聊天、命令行参数或代码。默认端点沿用项目镜像，镜像模式不会自动使用 HF 登录或 `HF_TOKEN`。上面的命令为受限数据显式指定官方端点，清单和文件使用同一来源。不要关闭证书校验。

### 官网连接超时且镜像可用时

先确认旧的 `main023.py` 已退出。镜像的清单 HTTP 200 只表示能读元数据。匿名访问标注或视频返回 `403 GatedRepo` 时仍需授权。优先沿用官方端点和所在机构信任的 HTTPS 代理。也可以明确选择[第三方 HF-Mirror 的受限仓库下载方式](https://hf-mirror.com/)。

**只有信任 hf-mirror.com 且同意向它提供单独的令牌时才使用下列命令。** 先在官网取得 MLVU/MVLU 的访问权，按[HF 令牌说明](https://huggingface.co/docs/hub/security-tokens)为该数据集单独创建细粒度只读令牌。终端提示时输入，勿用日常令牌或写权限令牌。两批均完成后可以撤销此专用令牌。

```bash
cd /workspace/experiment && git pull --ff-only &&
HF_ENDPOINT=https://hf-mirror.com bash exp/023-mlvu/start.sh --release-a --mirror-token
```

`--mirror-token` 仅允许精确的 HTTPS 镜像地址。脚本从终端隐藏读取专用令牌，用文件描述符传给后台下载进程，仅为锁定版本的 MLVU 文件请求添加认证头。清单请求不带这个令牌。普通镜像模式和官方模式的凭据保持分离。运行日志只记录失败域名和错误类别，连接超时可与 HTTP 429 限流区分。若已认证仍返回 403，检查数据集授权、令牌读取范围和镜像返回的错误。遇到其他下载域名超时要单独核查该域名的连通性。

若右键粘贴时出现 `^[[200~` 或 `^[[201~`，启动器会清理这些边界标记与首尾空白。默认隐藏输入。如需在本次终端看到粘贴内容，可以在启动命令前添加 `MLVU_SHOW_TOKEN=1`。明文会留在终端滚动记录里，请勿分享截图。

### 两批执行与释放顺序

1. 先检查全部七份 JSON、答案和引用的视频清单。A 批包括 2 needle、4 count 和 5 order，约 117.65 GiB。
2. 逐视频保存三组结果。全部题目和稀疏位置回读核验后，登记 A 批，提交并推送。校验远端 main 和当前提交一致，结果文件均已纳入提交。
3. `--release-a` 表示同意在上述核验通过后删除 023 新建的 A 批 MP4。逐个比对创建记录、真实路径、文件身份和 SHA-256。不会清理原本已有的文件、标注或断点。若 A 批已提前另行下载，这些已有文件会保留。
4. 重新预检空间，准备 B 批的 1 plotQA、3 ego、6 anomaly_reco 和 7 topic_reasoning，硬链接去重后约 128.72 GiB。自动运行并合并两批、提交七项总表。完成标记为 `023 submitted`。**默认保留 B 批。**

默认每批预留 40 GiB，启动前至少需要约 158 和 169 GiB 可用空间。写入每块视频数据前重新检查，空间不足会停下并保留断点。默认单流限速 8 MiB/s，可显式设置 `MLVU_MIB_S` 和 `MLVU_RESERVE_GIB`。默认数据根目录为 `assets/datasets/mlvu`，可设置 `MLVU_ROOT` 指向支持硬链接的专用目录。恢复和释放时使用同一路径。只准备七份标注可执行 `HF_ENDPOINT=https://huggingface.co bash exp/023-mlvu/run.sh prepare`。若希望先停在 A 批，不做自动释放，用 `start.sh --keep-a` 替代 `start.sh --release-a`。

### 查看进度和恢复

```bash
cd /workspace/experiment
bash exp/023-mlvu/run.sh status
tail -n 40 -f 023.log
```

Ctrl+C 只退出日志跟踪。各卡日志、逐视频断点和错误信息位于 `assets/runs/023/mlvu-dev-<代码前十位>/{a,b}/`。同一版本重新执行启动命令会跳过已归档的批次和已保存的视频。下载阶段支持断点续传。若原视频已释放，A 批仍能从归档恢复。保留原版代码和两份登记表的干净工作区，避免同时运行其他会提交结果的作业。推送失败时先解决网络或分支问题，再重新启动同一命令。不要直接删除批次目录。

如确实要释放 B 批，在两个批次和总表均已推送后执行下列命令。也可用 `release-a` 单独处理已归档的 A 批。仅已登记为本次下载新建的视频有资格释放。

```bash
cd /workspace/experiment && bash exp/023-mlvu/run.sh release-b
```

## 归档与复查

每批 `results/*-{a,b}.json` 保存锁定版本、任务与行号、原标注摘要、内容哈希、采样帧数、时间戳摘要、逐组选项分数、预测、是否正确、读出长度及分项统计。原始题面和正确答案仍在服务器七份 JSON 中。对应的 `.npz` 按 JSON 的视频顺序保存稀疏位置。对第 i 行切片 `deltas[offsets[i]:offsets[i+1]]` 后执行 `numpy.cumsum(..., dtype=numpy.int64)` 还原绝对位置，除以 196 取商和余数得到采样帧和网格坐标。最近三帧和完整组可由采样帧数与这些位置重建。保留结果可复算统计，重新推理仍需要视频。

已提交两批归档后，服务器执行 `bash exp/023-mlvu/run.sh report` 可离线重算 `*-summary.json` 及 `*-summary.csv`。本机合成测试使用 `python -B -m unittest discover -s exp/023-mlvu -v`，含临时本地 Git 仓库的失败与恢复验证，没有真实数据和模型运行。
