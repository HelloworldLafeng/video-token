"""Register completed summaries for the subsequent explicit Git commit."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from data import ROOT, MODEL_REV, OVO_REV, SB_REV


def put_row(path, key, row):
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith(f"| {key} |"):
            lines[i] = row
            break
    else:
        lines.append(row)
    path.write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("summaries", type=Path, nargs="+")
    args = p.parse_args()
    for path in args.summaries:
        summary = json.loads(path.read_text())
        all_scores = summary["scores"]["all"]
        cfg = summary["protocol"]
        key = path.stem
        rel = path.resolve().relative_to(ROOT)
        scores = all_scores["accuracy_pct"]
        acc = " / ".join(f"{scores[g]:.2f}" for g in ("A", "S", "T0", "Tm"))
        recorded = datetime.now(timezone.utc).date().isoformat()
        row = (f"| {key} | {recorded} | {cfg['dataset']} | {all_scores['videos']} / {all_scores['questions']} | "
               f"{acc} | [{cfg['code'][:10]}](../{rel.as_posix()}) |")
        put_row(ROOT / "doc/experiments.md", key, row)
        inventory = ROOT / "doc/assets.md"
        row = f"| 主模型 | 已用于服务器推理，revision \x60{MODEL_REV}\x60 |"
        put_row(inventory, "主模型", row)
        rev = SB_REV if cfg["dataset"] == "streamingbench" else OVO_REV
        key = path.stem
        row = (f"| {key} | 实际读取 {all_scores['videos']} 个视频，数据 revision \x60{rev}\x60 |")
        put_row(inventory, key, row)


if __name__ == "__main__":
    main()
