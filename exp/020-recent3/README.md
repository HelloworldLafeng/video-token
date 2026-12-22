# 实验 020　每四帧保留 16 个位置时，补齐最近三帧有多大作用？

固定每窗 8 个 Anchor 和 8 个 Sweep。只改变是否额外保存并读出最近三个采样帧的完整网格。

| 近期完整帧数 | 读出内容 | 来源 |
|---|---|---|
| R=3（默认） | 稀疏历史与最近三帧的完整网格去重合并 | 复用 [019 的 16 组](../019-visual-budget/results/ovo-rt-bt-full-fps0.5-auto8-budget-91c03aaee6.json)，RT 68.56%，BT 49.93%，均分 59.25% |
| R=0 | 只有稀疏历史，最近三帧中已选的位置仍保留 | 020 唯一新组 |

**主比较为 R=3 减 R=0 的两类均分差**，正值表示补齐最近三帧后得分更高。另报 RT、BT、九项成绩、从 R=0 切换到 R=3 后同题改对和改错数、额外视觉输入量和刷新后读出耗时。两组总输入长度允许不同，测量的是补齐操作的整体作用。该对照无法单独判断将同等数量的额外位置放在近期或更早帧哪个更好，也不能单独解释 16 相对 64 的优势。

## 协议

沿用 019 的冻结 OneVision 7B、FP16、0.5 FPS、AUTO-8、每批 16 帧、种子 42、最多 64 个历史窗口。按同一时间线回放 OVO-Bench 的 512 个视频和 1,468 道 RT/BT 题，未满四帧的窗口只做临时预览。提示、候选字母打分、非空帧之间插入换行的规则均不变。关闭补齐后，最近帧可能没有位置入选，不为该帧添加额外位置或分隔符。

优先复用 014 或 019 的输入校验。新机器只在 020 目录重建 CPU 解码校验。锁定 019 的配置、验证摘要、预测和时间。有 019 逐视频断点时，额外核对逐题可见前缀、稀疏位置摘要和提示长度。缺少旧断点时仍用已提交的 019 逐题预测配对，JSON 的 `checked_019_sparse_positions` 记录实际核对位置摘要的题数。汇总中的 `recent3_minus_sparse` 给出差值和翻转数。程序沿用旧版模型加载器的内部标识 `ours_recent3`，实际近期帧数以 `recent_frames` 和逐题的 `extra_tokens` 为准。

## 服务器启动

已有服务器仓库可直接执行。按实际分配设置显卡，若仅允许 5、6、7 号卡，将 `EXTRA_GPU_IDS` 设为空串。

```bash
cd /workspace/experiment && git pull --ff-only && GPU_IDS=5,6,7 EXTRA_GPU_IDS=0,1,2,3,4 MAX_GPUS=4 bash exp/020-recent3/start.sh
```

首次克隆和后续更新均可使用以下入口。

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
  bash exp/020-recent3/start.sh
)
```

后台入口返回 PID，执行公共 `scripts/setup-env.sh`、激活 `video-token`、检查并按需补齐模型和数据。显式 `HF_ENDPOINT` 优先于 `scripts/hf-endpoint`。然后独立运行 R=0、汇总、登记并推送。保持暂存区和两张登记表没有无关改动。自动提交仅涉及 `doc/experiments.md`、`doc/assets.md` 以及本目录 `results/` 下的 JSON（含配置）和 CSV。看到 `020 submitted` 表示提交已推送。

## 查看进度与恢复

```bash
cd /workspace/experiment
bash exp/020-recent3/run.sh status
tail -n 40 -f 020.log
```

日志跟踪可用 Ctrl+C 退出。各卡日志和逐视频断点在 `assets/runs/020/ovo-rt-bt-full-fps0.5-b16-recent0-<代码前十位>/budget-16/`。同版本重新启动可续跑。仅需提交结果时使用 `bash exp/020-recent3/run.sh submit`。若已提交且仅推送失败，解决分支或网络问题后使用 `git push origin HEAD`。

分步入口 `run.sh prepare` 准备与校验，`run` 执行并汇总，`report` 只重建报告，`register` 另登记，`submit` 再提交并推送，`run-submit` 执行全流程。本机运行 `python -B -m unittest discover -s exp/020-recent3 -v` 进行合成检查。
