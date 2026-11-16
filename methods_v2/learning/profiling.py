"""训练热路径的轻量进程内存观测。"""

from pathlib import Path


def process_memory(pid=None):
    """返回 Linux 进程当前 RSS 与累计峰值，单位 MiB。"""
    status = Path(f"/proc/{pid if pid is not None else 'self'}/status")
    values = {}
    for line in status.read_text(encoding="utf-8").splitlines():
        key = line.split(":", 1)[0]
        if key in ("VmRSS", "VmHWM"):
            values[key] = int(line.split()[1]) / 1024.0
    return {"rss_mb": values["VmRSS"], "peak_rss_mb": values["VmHWM"]}


def aggregate_process_memory(pids):
    """汇总一组常驻采样进程的当前 RSS 和各自累计峰值。"""
    rows = [process_memory(pid) for pid in pids]
    return {
        "rss_mb_sum": sum(row["rss_mb"] for row in rows),
        "rss_mb_max": max(row["rss_mb"] for row in rows),
        "peak_rss_mb_sum": sum(row["peak_rss_mb"] for row in rows),
        "peak_rss_mb_max": max(row["peak_rss_mb"] for row in rows),
    }
