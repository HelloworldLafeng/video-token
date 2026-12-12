# 实验登记

| 编号 | 核心目的 | 状态 | 实验代码提交 | 实测结果 |
|---|---|---|---|---|
| 001 | 在问题未知的流式视频中，固定同一批 KeyDiff 锚点和缓存预算，检验保留哪类上下文对后续问答有帮助。 | StreamingBench 已评测 499/500 个视频，七组统一排除 sample_332（H.264 解码异常） | [实验代码和运行方法](../exp/001-anchor-context/README.md)，每次汇总记录 Git 修订 | [499 个视频、2495 题](../exp/001-anchor-context/results/streamingbench-excl332-0ffdc842fb.json) |

## 001 锚点的空间与时间上下文

- **主模型与数据**：冻结 LLaVA-OneVision Qwen2 7B OV。主评测使用 StreamingBench 的 Real-Time Visual Understanding 子集，配置冻结后在 OVO-Bench 的 Real-Time Visual Perception 和 Backward Tracing 子集上验证。
- **主对照**：每个窗口共用 Top-32 锚点。主基线将剩余 32 个名额给 KeyDiff 第 33–64 名。三个实验组分别保留同帧空间邻居、历史帧同坐标或同一历史帧中的运动匹配位置。加入保持各帧选中数量的打乱位置对照。
- **评测**：只使用提问时已到达的帧。按唯一 token 计预算，复用官方题目、答案和题型。报告同题配对准确率差和按视频重采样的区间，同时记录实际上下文占比和匹配开销。全流程无需新增人工标注。
- **辅助诊断**：可单独用 TAP-Vid 已有点轨迹检验匹配质量。主评测可以独立执行。
- **结果登记**：服务器运行后补充日期、代码提交、配置、完成或失败情况、小型结果文件相对路径及主要发现。

### 服务器完成记录

| 运行 | 登记日（UTC） | 数据集 | 视频数 / 题数 | A / S / T0 / Tm 准确率（%） | 代码版本与结果 |
|---|---|---|---|---|---|
| streamingbench-excl332-0ffdc842fb | 2026-12-12 | streamingbench | 499 / 2495 | 67.29 / 67.66 / 66.29 / 66.25 | [0ffdc842fb](../exp/001-anchor-context/results/streamingbench-excl332-0ffdc842fb.json) |
