"""只读查看指定实验各训练种子的进程、进度和日志健康度。"""

import argparse
from collections import deque
from datetime import datetime, timedelta, timezone
import heapq
import json
import math
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NAME = "s3-follow-hgnn-mlp-gamma50_1123"
ZONE = timezone(timedelta(hours=8))


def parse_seed(value):
    """将 seed11 或 11 转为训练种子编号。"""
    number = value.removeprefix("seed")
    if not number.isdecimal():
        raise argparse.ArgumentTypeError("种子请写成 seed11 或 11")
    return int(number)


def is_finite(value):
    """检查一条日志中的浮点数及其嵌套字段是否有限。"""
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(is_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(is_finite(item) for item in value)
    return True


def format_number(value, spec=".6f", scale=1):
    """格式化日志数值，缺失字段显示破折号。"""
    if value is None:
        return "—"
    return format(value * scale, spec)


def format_duration(seconds):
    """将时长显示为小时、分钟和秒。"""
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def read_processes(name):
    """按完整实验名和种子参数匹配当前用户的训练进程。"""
    output = subprocess.check_output(
        ["ps", "-ww", "-u", str(os.getuid()),
         "-o", "pid=,etime=,pcpu=,rss=,args="],
        text=True,
    )
    processes = {}
    for line in output.splitlines():
        fields = line.split(None, 4)
        command = fields[4].split()
        if not any(part.endswith("experiments_v2/runs/train.py") for part in command):
            continue
        if "train" not in command or "--name" not in command:
            continue
        if command[command.index("--name") + 1] != name:
            continue
        if "--seed" in command:
            seed = int(command[command.index("--seed") + 1])
        elif "--resume" in command:
            # 项目的续训命令从 checkpoint 所在的 seed 目录恢复编号。
            checkpoint = Path(command[command.index("--resume") + 1])
            seed = parse_seed(checkpoint.parents[1].name)
        else:
            continue
        processes.setdefault(seed, []).append(line.strip())
    return processes


def report_seed(directory, seed, processes, target):
    """打印一个种子的真实训练进度、完整性和异常记录数。"""
    path = directory / f"seed{seed}" / "metrics.jsonl"
    latest = {}
    evaluation = {}
    evaluated = False
    configuration = {}
    update_times = deque(maxlen=10)
    evaluation_times = deque(maxlen=3)
    episode_times = []
    invalid_count = nonfinite_count = 0
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                # 训练可能正在写最后一行，只读取完整记录。
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                invalid_count += row.get("invalid_placements", 0) > 0
                nonfinite_count += not is_finite(row)
                if row["kind"] == "configuration":
                    configuration = row["method"]
                    update_times.clear()
                    evaluation_times.clear()
                    episode_times.clear()
                if row["kind"] == "update":
                    latest = row
                    if row.get("elapsed_s") is not None:
                        update_times.append(row["elapsed_s"])
                if row["kind"] == "evaluation_episode" and row.get("elapsed_s") is not None:
                    episode_times.append(row["elapsed_s"])
                if row["kind"] == "evaluation":
                    evaluation = row
                    evaluated |= row["update"] == target
                    workers = configuration.get("rollout_workers")
                    if episode_times and workers:
                        # 按采样进程数模拟回合并行，估计这一轮评估耗时。
                        loads = [0.0] * min(workers, len(episode_times))
                        for elapsed in episode_times:
                            heapq.heappush(loads, heapq.heappop(loads) + elapsed)
                        evaluation_times.append(max(loads))
                    episode_times.clear()

    running = processes.get(seed, [])
    checkpoint = path.parent / "checkpoints" / f"checkpoint_{target:04d}.pt"
    complete = latest.get("update") == target and checkpoint.is_file() and evaluated
    if running:
        state = "运行中"
    elif complete:
        state = "已完成"
    elif not path.exists():
        state = "尚无训练进程和日志"
    else:
        state = "需检查，进程已退出且产物尚未完整"

    print(f"\nseed{seed}  {state}")
    if latest:
        update = latest["update"]
        print(f"  进度  {update}/{target} 次更新  ({update / target:.1%})")
    elif running:
        print(f"  进度  等待首次更新完成，目标 {target} 次")
    else:
        print("  进度  暂无已完成更新")
    if running:
        if latest.get("update", 0) >= target:
            print("  预计  更新已到目标，正在完成评估和保存等收尾工作")
        elif update_times:
            average = sum(update_times) / len(update_times)
            remaining = (target - latest["update"]) * average
            basis = f"最近 {len(update_times)} 次平均 {average:.1f} s/更新"
            interval = configuration.get("evaluation_interval")
            if evaluation_times and interval:
                count = target // interval - evaluation.get("update", 0) // interval
                duration = sum(evaluation_times) / len(evaluation_times)
                remaining += count * duration
                basis += f"，并行评估约 {duration:.1f} s/轮"
            else:
                basis += "，评估开销待测"
            finish = datetime.now(ZONE) + timedelta(seconds=remaining)
            print(f"  预计  {finish:%m-%d %H:%M} 北京时间完成  |  剩余约 {format_duration(remaining)}")
            print(f"  依据  {basis}")
        else:
            print("  预计  暂无法估计，等待首个有效更新耗时")
    if evaluation:
        print(
            f"  评估  第 {evaluation['update']} 次"
            f"  |  时延 {format_number(evaluation.get('average_delay_s'))} s"
            f"  |  按时率 {format_number(evaluation.get('on_time_rate'), '.2%')}"
            f"  |  回报 {format_number(evaluation.get('episode_return'), '.2f')}"
        )
    elif path.exists():
        print("  评估  尚无固定评估记录")
    if latest:
        print(
            f"  训练  时延 {format_number(latest.get('average_delay_s'))} s"
            f"  |  策略损失 {format_number(latest.get('policy_loss'))}"
            f"  |  Actor梯度 {format_number(latest.get('actor_grad_norm'))}"
        )
        print(
            f"  耗时  采样 {format_number(latest.get('sampling_s'), '.1f')} s"
            f"  +  PPO更新 {format_number(latest.get('update_s'), '.1f')} s"
        )
        print(
            f"  内存  主进程峰值 {format_number(latest.get('parent_peak_rss_mb'), '.2f', 1 / 1024)} GiB"
            f"  |  采样进程峰值之和 {format_number(latest.get('workers_peak_rss_mb_sum'), '.2f', 1 / 1024)} GiB"
        )
    if path.exists():
        modified = path.stat().st_mtime
        updated_at = datetime.fromtimestamp(modified, ZONE).strftime("%m-%d %H:%M:%S")
        age = format_duration(time.time() - modified)
        print(f"  日志  {updated_at} 更新  |  距今 {age}")
        health = "正常" if invalid_count == 0 and nonfinite_count == 0 else "发现异常"
        print(f"  健康  {health}  |  非法放置 {invalid_count} 条  |  非有限数值 {nonfinite_count} 条")
    else:
        print("  日志  尚未生成")
    for line in running:
        pid, elapsed, cpu, rss, _command = line.split(None, 4)
        print(
            f"  进程  PID {pid}  |  已运行 {elapsed}"
            f"  |  平均CPU {float(cpu):.1f}%  |  当前内存 {int(rss) / 1048576:.2f} GiB"
        )
    if not running:
        print("  进程  无运行中的训练主进程")


def main():
    """解析实验名和种子列表，并打印一次进度快照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", nargs="+", type=parse_seed, help="任意种子编号，如 10 11 12")
    parser.add_argument("--name", default=DEFAULT_NAME, help="实验名，默认 %(default)s")
    parser.add_argument("--updates", type=int, default=200, help="目标更新次数，默认 %(default)s")
    options = parser.parse_args()
    if options.updates <= 0:
        parser.error("--updates 必须大于 0")
    directory = ROOT / "output" / "runs" / options.name
    print(f"实验  {options.name}")
    print(f"查询  {datetime.now(ZONE):%Y-%m-%d %H:%M:%S} 北京时间")
    print(f"目录  {directory}")
    processes = read_processes(options.name)
    for seed in options.seeds:
        report_seed(directory, seed, processes, options.updates)
    print("\n提示  PPO 更新期间日志会暂时停止刷新；预计时间随服务器负载变化。")


if __name__ == "__main__":
    main()
