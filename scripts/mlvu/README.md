# 分批准备 MLVU-Dev

仅准备[开发集](https://huggingface.co/datasets/MLVU/MVLU)，锁定 `06ddc388aa34746b3abba77972b7a7dfd977f7a3`。与 022 独立，不启动模型、不写实验登记表。022 使用 OneVision 和 OVO-Bench。编译现有论文不依赖 StreamingBench 原视频，重跑 001–006、016、017 时仍需这些视频。

## 按可用空间选择任务

根据锁定版本的文件大小与内容哈希计算。以下数值包含 JSON，按 GiB 计，未含文件系统开销。每批均按完整任务准备。两批间无重复视频。分批仅用于安排存储，不能把单批结果当作七项均分。

| 参数 | 任务 | 视频路径数 | 去重后视频数 | 所需空间 | 含默认预留的可用空间下限（向上取整） |
|---|---|---:|---:|---:|---:|
| `batch-a` | 2 needle、4 count、5 order | 719 | 719 | 117.65 | 158 |
| `batch-b` | 1 plotQA、3 ego、6 anomaly_reco、7 topic_reasoning | 837 | 675 | 128.72 | 169 |
| `mc` | 七项选择题 | 1,556 | 1,394 | 246.36 | 287 |
| `all` | 七项选择题和 8 sub_scene、9 summary | 2,106 | 1,595 | 334.38 | 375 |

可直接指定编号，例如 `2` 或 `2,4,5`。可用 171 GiB 时能单独存放任一批，无法同时保留两批。先完成第一批的后续使用，再安排外部归档或扩容。脚本不自动腾空目录或启动下一批。换到新盘时，先确认挂载点可写且持久，再将 `MLVU_ROOT` 指向该盘上的专用目录，预检和下载使用相同的设置。

## 服务器使用

首次克隆时在 `/workspace` 下执行 `git clone git@github.com:HelloworldLafeng/video-token.git experiment`。首次配置共用环境执行 `bash scripts/setup-env.sh`，已有环境则直接复用。脚本会激活 `video-token`。下面的预检只读文件清单、本地文件大小和剩余空间，不下载标注或视频。

```bash
cd /workspace/experiment
git pull --ff-only
bash scripts/mlvu/run.sh plan batch-a
```

访问受限文件前，用自己的 HF 账号在[数据集页面](https://huggingface.co/datasets/MLVU/MVLU)确认使用条款并取得读取权限。默认从 `scripts/hf-endpoint` 读取镜像地址。显式设置 `HF_ENDPOINT` 时，版本查询和文件下载都使用指定端点。脚本仅在官方端点使用 HF 令牌。下面的命令只对本次下载指定官方端点，复用已有登录，未登录时在终端隐藏输入令牌。不要将令牌写进命令、日志或仓库。

```bash
cd /workspace/experiment
HF_ENDPOINT=https://huggingface.co bash scripts/mlvu/run.sh start batch-a
```

启动后立即返回 PID，启动检查和下载在后台进行。另行执行以下命令查看日志，Ctrl+C 仅退出跟踪。以日志末尾的全部校验通过为完成标志。下载完成后再登记服务器上实际可用的任务。

```bash
tail -n 20 -f "${MLVU_ROOT:-assets/datasets/mlvu}/download.log"
```

- 单进程低优先级串行传输，默认限速 8 MiB/s，预留 40 GiB。可在参数末尾添加 `--mib-s 4` 降低限速。预检和下载均接受 `--reserve-gib`，按实际可用空间判断。共享存储可能随时变化，每个数据块写入前再次检查。其他作业仍可能影响计时，正式测速时可以错开下载。
- 默认目录为 `assets/datasets/mlvu/`。保留上游的 `MLVU/json/` 和 `MLVU/video/` 布局。视频是独立 MP4，无须解压。相同内容以硬链接复用，需在同一支持硬链接的文件系统上。请勿原地修改这些文件。
- 复用本地校验过的版本清单。下载时核对已有文件和新文件，视频用 SHA-256，标注用 Git blob ID。通过校验才发布文件。网络故障重试，断点保存在 `.partial/`，重新执行相同的启动命令可继续。哈希不符时保留异常文件并停止，先核查日志中的路径。脚本不覆盖已有视频。
- 离线自检用 `python -B -m unittest discover -s scripts/mlvu -v`。测试使用临时目录和模拟响应，不需要服务器数据或 HF 令牌。
