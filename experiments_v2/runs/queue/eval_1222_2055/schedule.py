"""按各个种子的实际续训批次核对分段评估计划。"""
import json
from pathlib import Path


def evaluation_points(seed, final):
    """从首个使用 200 批间隔的续训配置确定分界。"""
    with (Path(seed) / "metrics.jsonl").open() as stream:
        for line in stream:
            if '"configuration"' not in line:
                continue
            row = json.loads(line)
            if row["kind"] == "configuration" and row["eval_every"] == 200:
                cut = row["start_update"]
                break
        else:
            raise ValueError(f"{seed} 缺少评估切换配置")
    assert cut % 4000 == 0
    return [*range(2000, cut + 1, 2000), *range(cut + 200, final + 1, 200)]

