# 实验 010　帧间分隔、时间戳和像素梯度的独立对照

目标是在原始 OVO-Bench 时间线上检查三个单独的改动能否改善 Recent-3 D。主指标为 RT 与 BT 两类均分。分开报告 ASI、HLD、其他七项与额外开销。沿用 009 的 0.5 FPS、FP16、种子 42、每 16 帧写入、四帧选择窗口和冻结的 LLaVA-OneVision 7B OV。512 个视频、1,468 道题。没有修改解码、多线程设置或问题频率。

## 一键启动

在服务器 Bash 中执行。示例允许使用截图中的 0–7 号卡，请按分配范围设置。已有仓库，直接执行下面的命令。

```bash
cd /workspace/experiment && git pull --ff-only && GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 IDLE_COPIES=2 bash exp/010-temporal-cues/start.sh
```

首次克隆或更新也可用完整入口。

```bash
(
  set -e
  cd /workspace
  if [ ! -d experiment/.git ]; then
    git clone git@github.com:HelloworldLafeng/video-token.git experiment
  fi
  cd experiment
  git pull --ff-only
  export GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 IDLE_COPIES=2
  bash exp/010-temporal-cues/start.sh
)
```

`start.sh` 在后台依次执行公共环境配置、激活 video-token、准备缺少的资产、全量评测、结果核验、登记和推送。输出 PID 与日志位置。若上一步失败，后续步骤不会执行。复用模型、标注、视频及缓存，缺失时调用 001 下载脚本，显式 HF_ENDPOINT 优先于 scripts/hf-endpoint。无需下载三个外部方法的源码。启动前确保两份登记表没有无关改动。启动脚本始终为全量，主动清除 LIMIT_VIDEOS。

### 进度、检查与恢复

```bash
cd /workspace/experiment
tail -40 010.log
bash exp/010-temporal-cues/run.sh status
watch -n 30 'bash exp/010-temporal-cues/run.sh status'
```

所有卡优先领取 ASI 视频，同类内长前缀优先。status 展示各进程已完成数量和 ASI 命中数，148 题完成后给出相对 D 的净增题数。调度顺序不影响组内策略。完成 ASI 后自动继续其他任务。尚未完成整个子集时不作准确率比较。

工作目录为 `assets/runs/010/ovo-rt-bt-full-fps0.5-EFG-代码版本前十位/`。单个进程日志为 `gpu-编号-实例号.log`。逐视频结果及异常保存在 `ours_recent3/`。每个视频以文件锁领取，整段视频的三组结果齐全后才原子写入。若发生故障，处理原因并等待上一轮退出后，重复一键启动命令即可复用相同代码版本下的已有结果。必要时改为 `GPU_IDS=5,6,7 EXTRA_GPU_IDS="" IDLE_COPIES=1`。

公共环境已就绪时，可按需单独执行下列命令。检查和冒烟均为可选项。

```bash
cd /workspace/experiment
bash exp/010-temporal-cues/run.sh devices
bash exp/010-temporal-cues/run.sh prepare
GPU_IDS=5 EXTRA_GPU_IDS="" IDLE_COPIES=1 LIMIT_VIDEOS=1 bash exp/010-temporal-cues/run.sh run
```

限制模式仅写入 assets，不能提交。若结果已完成但未回传，可直接使用下面的命令，不需要重新推理。

```bash
cd /workspace/experiment
unset LIMIT_VIDEOS
bash exp/010-temporal-cues/run.sh report
bash exp/010-temporal-cues/run.sh submit
git status --short --branch
```

report 只生成汇总，register 增加登记，submit 复核后仅提交 doc/experiments.md、doc/assets.md 及 results/ 下本次包含配置的 JSON，然后推送。代码版本取最近影响 010 实现和所依赖源码、资产准备入口与历史结果的提交。

## 实验定义

[009 D](../009-d-timing/README.md) 是只读基线。E/F/G 均保留其系统消息、无 `image_newline` 设置、相同题干、选项顺序和合法候选字母打分。每题共用同一段提示文本和视频前缀，轮换 E、F、G 的读出顺序。全量只回放视频一次，执行 4,404 次新读出。D 的视觉记忆需要在本次回放中重建，不执行 D 的语言模型回答。

| 组 | 唯一改变的因素 | 不变部分 |
|---|---|---|
| D | 复用 009 已有结果 | 读出无帧标记，Oldest 同龄时用逐帧伪随机顺序 |
| E | 在相邻的非空采样帧之间插一个普通文本换行 embedding，词表 ID 198 | 与 D 相同的全部视觉位置，无时间标签 |
| F | 在每个非空稀疏历史窗口和最近三个完整采样帧各自的开头插入秒数标签 | 与 D 相同的全部视觉位置，无 E 的换行 |
| G | 在 Oldest 时间戳相等时按原始画面的亮度梯度降序排列，仍同分才沿用 D 的随机排列 | 与 D 一致的锚点、逐帧名额和最近三帧，无 E/F 的标记 |

- E 根据实际入选位置恢复帧号。相邻两行属于同一帧时不插入分隔符。第一帧前和最后一帧后均不插入。题目前原有的文本换行保留。模型学习的视觉结束向量在所有组中均禁用。
- F 使用原视频起点归零后的实际 PTS，向下取整为秒，例如 `8s:`。历史使用四帧窗口首个采样帧的 PTS，即使该帧获得零配额也保留其时间；近期帧使用自身时间。先按 D 对近期位置去重，空历史窗口不加标签。标签之间的时间间隔允许反映丢弃窗口。不会标记尚未到达的帧。
- G 单独维护位置入选时间。将解码得到的原图转为亮度图，双线性缩放至 224×224，逐像素累加向右、向下的绝对差，图外方向记零。按 14×14 个区域求和，每个区域 16×16 像素，排序等价于按均值排序。原来的投影前视觉时间差仍决定锚点与帧间配额。梯度只影响 Oldest 内同一入选时间戳的次序。未满四帧时预览并保留对应像素分数，只有完整窗口才提交历史。
- E/F 共用 007 的原始选择器和记忆。G 共享本批次的 SigLIP 输出、投影和最近三帧缓存，独立写入自己的稀疏位置。核验两套记忆的逐帧配额和实际读出视觉数量一致。读出时不会把某组预测传给另一组。

## 调度和结果解释

- 启动时读取两次 nvidia-smi，检查允许列表、可见性和 UUID。可见 A100 两次均有至少 21 GiB 空闲且利用率不超过 25% 才参与。两次已用显存均不超过 1 GiB 且利用率不超过 10% 的卡允许两个进程，其他达标卡只用一个。使用 `IDLE_COPIES=1` 可全部改为单实例。
- 串行装载模型并复查 GPU 与主机内存。若同卡已有本轮实例，第二个实例仍需空闲至少 32 GiB 且总占用不超过 28 GiB。CUDA 初始化后至少余 19 GiB，空闲卡与共享卡的单进程分配器上限分别为 22 和 19 GiB，同时预留至少 2 GiB。使用 009 的运行期余量检查。设备压力过大时仅退出本进程，未完成的视频可重新领取。缺失结果自动再调度一轮，优先在空闲卡单实例补齐。
- 这是准确率实验。共享解码、视觉编码、多进程及缓存复用使各组读出毫秒数只能用于诊断。E/F 的新增 token 数、G 的补充位置替换率、每题实际发生变化的视觉位置数及亮度梯度开销单独记录。不要用此次累计时间作为任何单组部署的端到端成绩。
- 默认按 009 的视频编号读取 D 逐题结果并核对题目、PTS 摘要、基础位置摘要和视觉 token 数。若 009 明细不全，可在 009 已证明和 008 D 的全部预测一致时回退到 008 D 同题结果。核对失败时只使用已提交的 009 汇总作点估计，不生成缺少配对依据的区间，也不重跑旧方法。
- 主比较为 E−D、F−D、G−D 的两类均分差。沿用 008 的 RT/BT 分层、按视频配对重采样 2,000 次，报告 95% 区间及三个主比较的 Bonferroni 校正区间。另看 ASI、各任务、非 HLD 命中及错对翻转。各组新增标记计入上下文开销。服务器保存选项 logits，Git 汇总保留按题号索引的预测、调度记录和统计结果。
- 本地合成测试可用 `python -m unittest discover -s exp/010-temporal-cues -v`。实际推理和数据评测在服务器运行。
