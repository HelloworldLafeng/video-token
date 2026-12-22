# 实验 021　仅看最近几帧能答对多少问题？

**主问题**　模型已经能看到最近三个完整采样帧时，加上更早的稀疏历史能否改善问答？主要比较完整系统与仅最近三帧，另外观察只看一帧、两帧和三帧时表现如何变化。

| 输出标识 | 每四帧稀疏位置 | 完整近期帧 | 视觉位置数 | 来源 |
|---|---:|---:|---:|---|
| recent1 | 0 | 1 | 最多 196 | 021 |
| recent2 | 0 | 2 | 最多 392 | 021 |
| recent3 | 0 | 3 | 最多 588 | 021 主对照 |
| full014 | 64（32+32） | 3 | 平均 2,200.84 | [014 已提交的完整系统](../014-auto8/results/ovo-rt-bt-full-fps0.5-auto8-2d0b7bb010.json) |

## 对照与计分

- **主比较**取 full014 减 recent3。014 先去掉稀疏历史中与最近三帧重叠的位置，再补齐三个完整网格。两组都能看到相同的近期画面，差别是完整系统还可读取较早的稀疏位置及相应帧分隔符。结果体现增加历史的整体收益，无法单独区分历史内容与输入长度的作用。
- **辅助比较**取 recent3 减 recent2、recent2 减 recent1。还列出 014 分别与仅一帧、仅两帧的差值，这两项同时改变历史和近期范围。只看近期的三组均关闭 Anchor 和 Sweep，不维护稀疏窗口。
- 沿用 014 的 OVO-Bench 实时感知（RT，837 题）和历史回溯（BT，631 题），共 512 个源视频、71,688 个采样帧。分别对六项和三项任务等权平均，再对 RT、BT 等权平均。保留九项成绩、同题改对与改错数。正差表示前者高于后者。
- 014 采用冻结的 LLaVA-OneVision Qwen2 7B OV、FP16、种子 42、AUTO-8、0.5 FPS、16 个采样帧一批写入。021 沿用这些设置，每题先刷新已到达的画面，绝不读取提问时刻之后的帧。最近 N 帧指最后 N 个已到达的采样帧。前缀不足 N 帧时使用全部已到达帧，不补帧、不跳题。
- 每段视频只回放一次。三个新组共享视觉编码，只保留最近三帧的完整投影网格，各自读取末尾一、二或三帧。相邻非空帧之间插入一个文本换行，使用相同系统消息、候选字母打分和 014 的 E 读出。每题三次独立语言模型前向，轮换顺序，不共享回答状态，共 4,404 次作答。
- 回放过程中单独计时每次刷新后读出，从读取视觉位置到选项决策。共享的写入和刷新只发生一次，日志中的整段回放耗时涵盖三种读出。014 的读出耗时取自独立运行，跨轮速度仅供参考。不将共享总时间或显存分摊给单组。

## 服务器入口

已有服务器仓库可直接执行。GPU 列表按实际分配调整，若只允许 5、6、7 号卡，设 `EXTRA_GPU_IDS=`。

```bash
cd /workspace/experiment && git pull --ff-only && GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 MAX_GPUS=4 bash exp/021-recent-only/start.sh
```

首次克隆与后续更新可共用以下命令。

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
  bash exp/021-recent-only/start.sh
)
```

启动后立即返回 PID。后台调用公共 `scripts/setup-env.sh` 并激活 `video-token`，复用 001 的模型和 OVO-Bench 下载入口，按需补齐缺失文件。显式 `HF_ENDPOINT` 优先于 `scripts/hf-endpoint`。优先读取服务器的 014 输入校验，旧记录缺失或过期时在 021 下重建 CPU 校验，并核对 014 的采样内容摘要。无需重跑 014，也不依赖 019 或 020 的结果。

## 进度、恢复与回传

```bash
cd /workspace/experiment
bash exp/021-recent-only/run.sh status
tail -n 40 -f 021.log
```

Ctrl+C 仅退出日志跟踪。每卡日志、逐视频断点与异常记录位于 `assets/runs/021/ovo-rt-bt-full-fps0.5-recent-only-<代码前十位>/`。旧加载器的内部路径仍使用 `ours_recent3`，每个断点同时保存三种近期读出的选项分数、预测、读出时间和帧范围。帧号从零开始，记录起点和不包含的终点。重启同一版本会跳过已完成的视频。

每题核对前缀、帧范围、分隔符、视觉输入长度、提示长度和预测。014 汇总的全部 1,468 道预测使用锁定标注核对。若有 014 逐视频记录，再逐题比对其前缀、提示长度和原始预测。旧记录的实际核对题数见 `checked_014_prompt_lengths`。

完成后自动登记并推送，日志显示 `021 submitted`。保持暂存区和两张登记表无无关改动。仅提交 `doc/experiments.md`、`doc/assets.md` 和本目录 `results/` 下的 JSON 与 CSV。CSV 四行按近期 1、2、3 帧和完整系统排列。JSON 包含运行配置、四组逐题预测、共享回放统计及五项配对结果，主结果在 `comparisons.full014_minus_recent3`。

分步入口为 `run.sh prepare` 准备、`run` 运行与汇总、`report` 重建报告、`register` 登记、`submit` 登记与推送、`run-submit` 执行全流程。仅需重新回传时执行 `bash exp/021-recent-only/run.sh submit`。若结果已提交但推送失败，解决分支或网络问题后执行 `git push origin HEAD`。

本机仅运行合成检查 `python -B -m unittest discover -s exp/021-recent-only -v`。
