"""刷新实验浏览链接，或在启动训练前登记其结果目录。"""

import argparse
import json
import os
from pathlib import Path
import re


OUTPUT = Path(__file__).resolve().parents[2] / "output"
HISTORY = re.compile(r"online-(HHM|NNM)-g(05|99)-s(\d+)_(\d{4})")
BATCHES = ("energy_1202", "g0_2x2x2_400_relay_1130", "hhm_1203",
           "observation_1202", "online_relay_1204")


def link_result(source, target):
    """建立相对软链接，重复刷新时保留已有的正确链接。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(source, target.parent)
    try:
        target.symlink_to(relative, target_is_directory=True)
    except FileExistsError:
        if not target.is_symlink() or os.readlink(target) != relative:
            raise


def add_run(run, root=OUTPUT, scope="runs", name=None):
    """按规范实验名登记一个结果，旧在线批次按种子归组。"""
    name = name or run.name
    target = root / "browse" / scope
    match = HISTORY.fullmatch(name)
    if match:
        network, gamma, seed, date = match.groups()
        group = f"s3-{network}-online-{50 if gamma == '05' else 99}_{date}"
        link_result(run / f"seed{seed}", target / "online" / "delay" / group / f"seed{seed}")
        return
    if re.match(r"(?:baselines|sweep|flight|heft|heftuav)(?:-|_)", name):
        target /= "baseline"
    else:
        fields = name.split("_", 1)[0].split("-")
        update = "replay" if "replay" in fields else "online" if "online" in fields else "episode"
        reward = "energy" if "energy" in fields else "delay"
        target = target / update / reward
    link_result(run, target / name)


def refresh(root=OUTPUT):
    """扫描正式结果与归档结果，补齐实验和对比汇总的入口。"""
    manifest = root / "browse" / "continuations.json"
    groups = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    grouped = {stage for group in groups.values() for stage in group["sources"]}
    for scope in ("runs", "archive"):
        base = root / scope
        for update in ("episode", "online", "replay"):
            for reward in ("delay", "energy"):
                (root / "browse" / scope / update / reward).mkdir(parents=True, exist_ok=True)
        (root / "browse" / scope / "baseline").mkdir(parents=True, exist_ok=True)
        candidates = base.iterdir() if scope == "runs" else base.rglob("*")
        for run in sorted(candidates):
            if scope == "runs" and run.name in grouped:
                continue
            if run.is_dir() and (any(run.glob("seed*/metrics.jsonl"))
                                 or ("-compare" in run.name and (run / "summary.json").is_file())):
                add_run(run, root, scope)
            elif scope == "runs" and run.is_dir() and run.name in BATCHES:
                link_result(run, root / "browse/runs/batches" / run.name)
    for name, group in groups.items():
        add_run(root / "runs" / group["result"], root, name=name)


def main():
    """刷新浏览目录，或用同一入口启动带显式输出路径的训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.launch is None:
        refresh()
        return
    command = args.launch
    if "--output" not in command or command.index("--output") + 1 == len(command):
        parser.error("--launch 的训练命令需要 --output 路径")
    run = Path(command[command.index("--output") + 1]).resolve()
    if run.parent == OUTPUT / "runs":
        run.mkdir(parents=True, exist_ok=True)
        add_run(run)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
