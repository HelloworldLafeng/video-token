# 实验 019　视觉 token 预算对准确率和读出耗时的影响

固定 Anchor 与 Sweep 各占一半，只改变每四个采样帧写入的稀疏视觉位置总数 B。观察 B 每翻一倍，两类均分和每题读出耗时分别变化多少。所有预算使用同一套帧间分配规则，本轮不再比较选点比例。

| 每窗 B | Anchor | Sweep | 稀疏保留比例（B / 784） | 结果来源 |
|---:|---:|---:|---:|---|
| 16 | 8 | 8 | 2.04% | 019 独立运行 |
| 32 | 16 | 16 | 4.08% | 019 独立运行 |
| 64 | 32 | 32 | 8.16% | [014 已提交的 Recent-3 E](../014-auto8/results/ovo-rt-bt-full-fps0.5-auto8-2d0b7bb010.json) |
| 128 | 64 | 64 | 16.33% | 019 独立运行 |

## 实验设计

- 冻结 LLaVA-OneVision Qwen2 7B OV，FP16，0.5 FPS，AUTO-8，每 16 个采样帧批量写入。复用 014 原始时间线的 512 个视频、71,688 个采样帧、837 道实时感知和 631 道历史回溯问题。每组重新解码一次，每题只根据提问时已到达的画面做一次选项决策。
- 每个完整窗口有 4 × 196 个候选位置。沿用 006 的时间差异全局稳定排序。前 B/2 名直接作为 Anchor，后 B/2 名只决定每帧分给 Sweep 的名额。各组按自己的入选结果更新历史，种子均为 42。未满四帧即提问时，只用可见帧分配 B 个名额，预览不改变后续正式历史。
- 固定最多 64 个历史窗口、最近三帧完整缓存、去重、系统提示和帧间换行。各题的可见前缀与文本提示相同。B 改变后，逐帧名额、去重时删去的重叠位置、非空帧数和实际输入长度都可能改变。
- 设提问时已采样 N 帧。基础稀疏位置数为 B × min(⌈N/4⌉, 64)，补齐最近三帧后按帧号和坐标去重。最终视觉长度上界为 64B + 588。例如，四种预算下只要视频前缀不超过三帧，实际读出的都是 N × 196 个视觉位置。汇总时保留所有问题，直接统计每题真实长度。

## 输出与比较

主指标是 RT、BT、两类均分和刷新后平均读出时间。RT 对六项准确率等权平均，BT 对三项等权平均，再对两类等权平均。读出从处理完已到达的待写入帧开始，直到得出选项决策，包含记忆读取、搬运、帧间换行组装与语言模型计算。沿用 [014 计时协议](../014-auto8/README.md)，加载、预热及输入校验均在计时外。

1. 四行 CSV 按 B 升序排列。`RT_BT_pct` 和 `read_ms_mean` 为主图数据。对照 `mean_visual_tokens`、`mean_LF_tokens` 和 `mean_input_tokens` 检查去重后的实际读出长度，最后一项还含提示、问题与选项。
2. `delta_vs_64_pp` 和 `read_delta_vs_64_ms` 为当前组减 64 的差值。`delta_vs_half_pp`、`read_delta_vs_half_ms`、`visual_delta_vs_half` 依次比较 32−16、64−32、128−64，16 的对应列留空。正值分别表示准确率更高、读出更慢、视觉序列更长。差值在舍入前计算。
3. JSON 保存配置、输入校验摘要、四组预测、九项成绩、耗时分解及三个新组的逐视频统计。014 的均分为 58.45%，读出为 185.23 毫秒/题。64 的预测和时间直接从 014 读取，代码不接受 64 作为运行参数。结果表注明来源，解释跨轮时间差时参照工作卡负载和 014 的固定 128 视频子集。

建议正文用一张表或两幅共用横轴的子图，横轴取 16、32、64、128。根据实测结果报告相邻预算的准确率增量和读出代价。若准确率没有随预算单调提高，保留该现象。

## 服务器运行

已有仓库可直接执行以下命令。显卡列表沿用 018，按分配范围修改。若仅允许用 5、6、7 号卡，把 `EXTRA_GPU_IDS` 设为空串。

```bash
cd /workspace/experiment && git pull --ff-only && GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 MAX_GPUS=4 bash exp/019-visual-budget/start.sh
```

首次克隆或后续更新可共用下列命令。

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
  bash exp/019-visual-budget/start.sh
)
```

启动后立即返回 PID。后台先执行 `scripts/setup-env.sh`，再由 `run.sh` 激活公共 `video-token` 环境。缺少 OneVision 或 OVO 资产时复用 001 下载入口，显式 `HF_ENDPOINT` 优先于 `scripts/hf-endpoint`。优先读取 014 的 AUTO-8 校验记录。全新机器在 019 下重建 CPU 输入校验，核对 014 帧内容摘要，无需重跑旧模型或准备 018 的运行断点。

三组依次运行，每张可用 A100 对应一个进程。预热和计时沿用 014。每组按视频保存断点，按预算校验预览次数、各半名额、可见前缀和实际读出长度。有 014 逐视频断点时再逐题核验公共提示长度和原始预测。缺少旧断点时仍用 014 汇总里的逐题结果配对。所有组完成后自动汇总并提交 `doc/experiments.md`、`doc/assets.md` 和本目录 `results/` 的 JSON 与 CSV。请保持暂存区和两张登记表无无关改动。

## 查看进度与续跑

进度查询和日志跟踪单独执行。Ctrl+C 退出日志跟踪。

```bash
cd /workspace/experiment
bash exp/019-visual-budget/run.sh status
tail -n 40 -f 019.log
```

日志出现 `019 submitted` 表示结果已推送。逐视频断点、异常文件与每卡日志位于 `assets/runs/019/ovo-rt-bt-full-fps0.5-auto8-budget-<代码前十位>/budget-{16,32,128}/`。同一版本重新启动会跳过已保存的结果。

`run.sh prepare` 准备并校验输入，`run` 运行和汇总，`report` 只重建报告，`register` 另写入登记表，`submit` 再提交推送，`run-submit` 连续执行全流程。如仅需重新提交结果，执行 `bash exp/019-visual-budget/run.sh submit`。若已提交且仅推送失败，解决分支或网络问题后执行 `git push origin HEAD`。

本机可用 `python -B -m unittest discover -s exp/019-visual-budget -v` 运行合成检查，不加载模型和评测视频。
