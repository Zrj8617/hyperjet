"""汇总共同折扣实验的日志、最终重放和配对比较。"""

import argparse
import csv
from datetime import datetime
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment_v2.settings import load_settings
from experiments_v2.runs import plot
from experiments_v2.runs.metrics import ENERGY_FIELDS, FlightStats, summarize


FIELDS = (
    "average_delay_s", "on_time_rate", "covered_share",
    "covered_average_delay_s", "covered_on_time_rate",
    "uncovered_average_delay_s", "uncovered_on_time_rate",
    "covered_task_ue_share", "covered_task_manager_share", "covered_task_neighbor_share",
    "invalid_placements", "episode_return", *ENERGY_FIELDS,
)
OLD_NAMES = (
    "s2-gamma99_1112", "s2-gamma80_1113b", "s2-gamma50_1113",
    "s1-heftuav_1111", "obs200-full_1111",
)
RULES = (("flight-follow_1108", "heft"), ("heftuav-follow_1111", "heft_uav"))


def read_json(path):
    """读取一个来源汇总。"""
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows, delimiter=","):
    """以全体记录的字段并集保存原始数值。"""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def finite_errors(value, prefix=""):
    """查出日志中实际出现的非有限数值字段。"""
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in finite_errors(v, f"{prefix}.{k}")]
    if isinstance(value, list):
        return [p for k, v in enumerate(value) for p in finite_errors(v, f"{prefix}[{k}]")]
    return [prefix] if isinstance(value, (float, int)) and not math.isfinite(value) else []


def merge_episodes(rows):
    """还原日志已有分子后调用正式汇总，不平均 episode 比例。"""
    metrics = []
    for row in rows:
        metrics.append(SimpleNamespace(
            offers=row["offers"], completed=row["completed"],
            covered_offers=row["covered_offers"], uncovered_offers=row["uncovered_offers"],
            covered_completed=row["covered_completed"], uncovered_completed=row["uncovered_completed"],
            covered_tasks=row["covered_tasks"], reward=row["episode_return"],
            delay_s=row["total_delay_s"],
            covered_delay_s=row["covered_average_delay_s"] * row["covered_offers"],
            uncovered_delay_s=row["uncovered_average_delay_s"] * row["uncovered_offers"],
            task_ue=row["covered_task_ue_share"] * row["covered_tasks"],
            task_manager=row["covered_task_manager_share"] * row["covered_tasks"],
            task_neighbor=row["covered_task_neighbor_share"] * row["covered_tasks"],
            invalid=row["invalid_placements"], energy={k: row[k] for k in ENERGY_FIELDS},
        ))
    return summarize(metrics)


def metric_diff(left, right):
    """逐字段返回实际绝对差。"""
    return {key: abs(float(left[key]) - float(right[key])) for key in FIELDS
            if key in left and key in right}


def replay_fields(summary):
    """读取既有重放的六项分段和全回合解释统计。"""
    fields = {f"flight_{key}": float(np.nanmean([
        np.nan if row[key] is None else row[key] for row in summary["flight_segments"]
    ])) for key in FlightStats.FIELDS}
    fields.update({key: summary[key] for key in (
        "flight_user_cosine", "out_of_bounds_uav_slot_share",
        "boundary_lt_30m_uav_slot_share",
    ) if key in summary})
    return fields


def compare_pair(left_name, right_name, finals, episodes):
    """按同训练种子和同评估回合配对，保留全部差值。"""
    details, by_seed = [], []
    for seed in (10, 11, 12):
        right_seed = seed if (right_name, seed) in finals else "rule"
        if (left_name, seed) not in finals or (right_name, right_seed) not in finals:
            continue
        left, right = finals[left_name, seed], finals[right_name, right_seed]
        wins = losses = ties = 0
        for ep in range(10):
            a, b = episodes.get((left_name, seed, ep)), episodes.get((right_name, right_seed, ep))
            if a is None or b is None:
                continue
            difference = a["average_delay_s"] - b["average_delay_s"]
            wins += difference < 0
            losses += difference > 0
            ties += difference == 0
            details.append(dict(left=left_name, right=right_name, train_seed=seed,
                                evaluation_seed=1, episode=ep, left_delay_s=a["average_delay_s"],
                                right_delay_s=b["average_delay_s"], difference_s=difference))
        by_seed.append(dict(train_seed=seed, difference_s=left["average_delay_s"] - right["average_delay_s"],
                            faster_episodes=wins, slower_episodes=losses, equal_episodes=ties))
    differences = [row["difference_s"] for row in by_seed]
    mean = float(np.mean(differences)) if differences else None
    direction = -1 if mean is not None and mean < 0 else 1
    passed = len(by_seed) == 3 and abs(mean) > 0.01 and all(
        row["difference_s"] * direction > 0 and
        row["faster_episodes" if direction < 0 else "slower_episodes"] >= 8
        for row in by_seed
    )
    for row in by_seed:
        details.append(dict(left=left_name, right=right_name, evaluation_seed=1,
                            episode="all", **row, comparison_mean_difference_s=mean,
                            meets_difference_criteria=passed))
    return details, dict(left=left_name, right=right_name, mean_difference_s=mean,
                        available_seed_count=len(by_seed), seeds=by_seed,
                        meets_difference_criteria=passed)


def main():
    """检查九次训练并导出统计表及七张图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    output = options.output
    output.mkdir(parents=True, exist_ok=True)
    figure_output = output / "figures"
    figure_output.mkdir(exist_ok=True)
    status_lines = options.relay.read_text().splitlines()
    tasks = {}
    for line in status_lines:
        match = re.search(r"(START|END) name=(\S+) gamma=(\S+) seed=(\d+)(?: exit=(\d+))?", line)
        if match:
            kind, name, gamma, seed, code = match.groups()
            row = tasks.setdefault((name, int(seed)), dict(name=name, seed=int(seed), gamma=float(gamma)))
            row["start" if kind == "START" else "end"] = line.split()[0]
            if code is not None:
                row["exit"] = int(code)
    joint_names = sorted({name for name, _ in tasks}, key=lambda n: -next(
        task["gamma"] for (name, _), task in tasks.items() if name == n
    ))
    finals, episodes, all_rows, replay_checks = {}, {}, {}, []
    missing, anomalies, sources = [], [], {}
    convergence_rows, final_rows, episode_rows = [], [], []
    for name in joint_names + list(OLD_NAMES):
        path = ROOT / "output/runs" / name
        rows = plot.load_seed_rows(path)
        all_rows[name] = rows
        sources[name] = [str(path / seed / "metrics.jsonl") for seed in rows]
        replay_path = ROOT / "output/checks/replay" / name / "summary.json"
        replay = read_json(replay_path) if replay_path.exists() else None
        for seed in (10, 11, 12):
            kinds = rows.get(f"seed{seed}")
            if kinds is None:
                missing.append(dict(name=name, seed=seed, field="metrics.jsonl", source=str(path / f"seed{seed}")))
                final_rows.append(dict(experiment=name, train_seed=seed, row_type="missing", update=200,
                                       source=str(path / f"seed{seed}/metrics.jsonl")))
                continue
            evaluations = [row for row in kinds.get("evaluation", []) if row["update"] == 200]
            if not evaluations:
                missing.append(dict(name=name, seed=seed, field="evaluation update200"))
                continue
            final = evaluations[-1]
            finals[name, seed] = final
            target_episodes = [row for row in kinds.get("evaluation_episode", []) if row["update"] == 200]
            for row in target_episodes:
                episodes[name, seed, row["episode"]] = row
                episode_rows.append(dict(experiment=name, train_seed=seed, evaluation_seed=1,
                                         source=str(path / f"seed{seed}/metrics.jsonl"), **row))
            record = dict(experiment=name, train_seed=seed, row_type="seed", update=200,
                          source=str(path / f"seed{seed}/metrics.jsonl"),
                          gamma=kinds["configuration"][-1]["method"]["gamma"],
                          **{key: final[key] for key in FIELDS if key in final})
            last_three = [row for row in kinds.get("evaluation", []) if row["update"] in (180, 190, 200)]
            record["last_three_evaluation_delay_s"] = float(np.mean([r["average_delay_s"] for r in last_three]))
            record["last_three_evaluation_count"] = len(last_three)
            selected_replay = None
            if replay:
                selected_replay = next((r for r in replay["summaries"]
                                        if f"_seed{seed}_checkpoint_0200" in r["checkpoint"]), None)
            if selected_replay:
                record.update(replay_fields(selected_replay))
            else:
                missing.append(dict(name=name, seed=seed, field="final replay flight explanations"))
            final_rows.append(record)
            if name not in joint_names:
                continue
            task = tasks[name, seed]
            task["duration_s"] = (datetime.fromisoformat(task["end"]) - datetime.fromisoformat(task["start"])).total_seconds()
            updates = kinds.get("update", [])
            task["updates_complete"] = [r["update"] for r in updates] == list(range(1, 201))
            task["checkpoint_count"] = len(list((path / f"seed{seed}/checkpoints").glob("checkpoint_*.pt")))
            task["evaluation_episode_count"] = len(target_episodes)
            task["evaluation_episode_set"] = sorted(r["episode"] for r in target_episodes)
            task["update_elapsed_mean_s"] = float(np.mean([r["elapsed_s"] for r in updates]))
            task["update_elapsed_std_s"] = float(np.std([r["elapsed_s"] for r in updates]))
            task["sampling_mean_s"] = float(np.mean([r["sampling_s"] for r in updates]))
            task["ppo_update_mean_s"] = float(np.mean([r["update_s"] for r in updates]))
            config = kinds["configuration"][0]
            task["configuration"] = config
            task["code_mtimes"] = {str(p): datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat()
                                    for p in [ROOT / "experiments_v2/runs/train.py",
                                              ROOT / "methods_v2/learning/mappo.py",
                                              ROOT / "methods_v2/mappo/policy.py"]}
            environment = {key: vars(value) for key, value in load_settings(path / "config")._asdict().items()}
            task["saved_environment_matches"] = environment == config["environment"]
            checkpoint_path = path / f"seed{seed}/checkpoints/checkpoint_0200.pt"
            task["checkpoint"] = str(checkpoint_path)
            task["checkpoint_exists"] = checkpoint_path.exists()
            if checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                task["checkpoint_args"] = checkpoint["args"]
                task["checkpoint_args_match"] = checkpoint["args"] == config["method"]
                task["checkpoint_update"] = checkpoint["update"]
                task["checkpoint_optimizers"] = [k for k in checkpoint if k.endswith("optimizer")]
                del checkpoint
            task["nonfinite"] = [dict(kind=k, index=i, fields=finite_errors(r))
                                 for k, rs in kinds.items() for i, r in enumerate(rs) if finite_errors(r)]
            task["invalid_placements_max"] = max(r.get("invalid_placements", 0) for rs in kinds.values() for r in rs)
            stdout = path / f"seed{seed}/stdout.log"
            error_words = ("traceback", "outofmemory", "out of memory", "killed",
                           "no space left", "unrecognized arguments")
            task["log_errors"] = [line for line in stdout.read_text().splitlines()
                                  if any(word in line.lower() for word in error_words)]
            if task["nonfinite"] or task["invalid_placements_max"] or task["log_errors"]:
                anomalies.append(dict(name=name, seed=seed, reason="see task diagnostics"))
            for first in range(1, 201, 10):
                values = [r["average_delay_s"] for r in updates if first <= r["update"] < first + 10]
                segment = dict(experiment=name, train_seed=seed, start_update=first,
                               end_update=first + 9, count=len(values), mean_s=float(np.mean(values)),
                               std_s=float(np.std(values)), values_s=json.dumps(values))
                convergence_rows.append(segment)
            before, last = convergence_rows[-2:]
            difference = last["mean_s"] - before["mean_s"]
            record.update(last_two_difference_s=difference, last_segment_std_s=last["std_s"],
                          last_segment_stable=abs(difference) < last["std_s"])
            if selected_replay:
                check = dict(experiment=name, train_seed=seed,
                             summary_abs_diff=metric_diff(final, selected_replay["episode"]),
                             weighted_episode_summary_abs_diff=metric_diff(final, merge_episodes(target_episodes)),
                             source=str(replay_path), episode_abs_diff={})
                replay_episodes = selected_replay.get("episode_metrics", [])
                for ep, row in zip(replay["episodes"], replay_episodes):
                    check["episode_abs_diff"][ep] = metric_diff(episodes[name, seed, ep], row)
                check["replay_episode_count"] = len(replay_episodes)
                check["max_summary_abs_diff"] = max(check["summary_abs_diff"].values())
                check["max_episode_abs_diff"] = max((v for d in check["episode_abs_diff"].values() for v in d.values()), default=None)
                replay_checks.append(check)
    baselines = {}
    for name, policy in RULES:
        path = ROOT / "output/runs" / name
        data = read_json(path / "summary.json")
        label = f"{name}:{policy}"
        final = data["policies"][policy]
        finals[label, "rule"] = final
        sources[label] = str(path / "summary.json")
        final_rows.append(dict(experiment=label, train_seed="rule", row_type="rule", update="",
                               **{k: final[k] for k in FIELDS if k in final}))
        baselines[f"Follow + {'global' if policy == 'heft' else 'per-UAV'} HEFT"] = dict(final, policy=policy)
        rule_rows = plot.load_seed_rows(path)
        for kinds in rule_rows.values():
            for row in kinds.get("baseline_episode", []):
                if row["policy"] != policy:
                    continue
                episodes[label, "rule", row["episode"]] = row
                episode_rows.append(dict(experiment=label, train_seed="rule", evaluation_seed=1, **row))
    groups = {}
    for name in joint_names + list(OLD_NAMES):
        records = [r for r in final_rows if r["experiment"] == name and r["row_type"] == "seed"]
        group = dict(seed_count=len(records), expected_seed_count=3)
        if len(records) == 3:
            for stat in ("mean", "std"):
                keys = list(FIELDS) + [k for k in records[0] if k.startswith("flight_") or k in (
                    "out_of_bounds_uav_slot_share", "boundary_lt_30m_uav_slot_share",
                    "last_three_evaluation_delay_s",
                )]
                result = {k: float(getattr(np, stat)([r[k] for r in records]))
                          for k in keys if all(k in r for r in records)}
                group[stat] = result
                final_rows.append(dict(experiment=name, train_seed=stat, row_type=stat, update=200, **result))
        groups[name] = group
    pairs = list(itertools.combinations(joint_names, 2)) + list(zip(joint_names, OLD_NAMES[:3]))
    pairs += [(name, ref) for name in joint_names for ref in list(OLD_NAMES[3:]) + [f"{n}:{p}" for n, p in RULES]]
    comparisons, comparison_rows = [], []
    for left, right in pairs:
        details, result = compare_pair(left, right, finals, episodes)
        comparisons.append(result)
        comparison_rows.extend(details)
    runs = [(f"Joint gamma={tasks[name, 10]['gamma']}", all_rows[name]) for name in joint_names]
    figures = [plot.save_evaluation(figure_output, runs, baselines, "average_delay_s", "Evaluation delay / s", "evaluation_delay.png"),
               plot.save_evaluation(figure_output, runs, baselines, "on_time_rate", "On-time rate (fraction)", "evaluation_on_time.png"),
               plot.save_coverage(figure_output, runs, baselines), plot.save_health(figure_output, runs)]
    figure, _ = plot.save_convergence(figure_output, runs, {})
    figures.append(figure)
    segment_paths = [ROOT / "output/checks/replay" / n / "summary.json"
                     for n in joint_names + ["s2-gamma50_1113", "s1-heftuav_1111"]]
    available = [p for p in segment_paths if p.exists()]
    if available:
        figures.append(plot.save_segments(figure_output, available))
    figures.append(plot.save_matched(figure_output, [(tasks[n, 10]["gamma"], all_rows[n], all_rows[old])
                                            for n, old in zip(joint_names, OLD_NAMES[:3])]))
    write_csv(output / "final_evaluation.csv", final_rows)
    write_csv(output / "evaluation_episodes.csv", episode_rows)
    write_csv(output / "per_episode_comparison.csv", comparison_rows)
    write_csv(output / "convergence.csv", convergence_rows)
    write_csv(output / "registration_block.tsv", [r for r in final_rows if r["experiment"] in joint_names], "\t")
    version = {key: subprocess.check_output(["git", "-c", "core.autocrlf=true", *args], cwd=ROOT, text=True)
               for key, args in {"branch": ["branch", "--show-current"], "head": ["rev-parse", "HEAD"],
                                 "dirty": ["status", "--short"]}.items()}
    (output / "version.diff").write_text(subprocess.check_output([
        "git", "-c", "core.autocrlf=true", "diff", "--", "config/methods/mappo.toml",
        "experiments_v2/runs/train.py", "methods_v2/learning", "methods_v2/mappo",
        "experiments_v2/checks/replay.py", "experiments_v2/runs/plot.py",
    ], cwd=ROOT, text=True), encoding="utf-8")
    summary = dict(sources=sources, relay=str(options.relay), relay_status=status_lines,
                   actual_start=min(t["start"] for t in tasks.values()),
                   actual_end=max(t["end"] for t in tasks.values()),
                   actual_total_elapsed_s=(max(datetime.fromisoformat(t["end"]) for t in tasks.values())
                                           - min(datetime.fromisoformat(t["start"]) for t in tasks.values())).total_seconds(),
                   tasks=list(tasks.values()), version=version, groups=groups, comparisons=comparisons,
                   replay_checks=replay_checks, missing=missing, anomalies=anomalies,
                   figures=[str(p) for p in figures],
                   definitions=dict(primary_update=200, evaluation_seed=1, evaluation_episodes=list(range(10)),
                                    seed_aggregation="equal weight mean and population std ddof=0",
                                    within_seed="runs.metrics.summarize; DAG/task numerators pooled",
                                    energy="mean per evaluation episode, joules",
                                    convergence="train average_delay_s, blocks of 10, population std",
                                    flight_explanations="existing replay statistics; flight_* is mean of 10 equal-duration segments",
                                    complete_joint_regression="not performed; replay is not gradient/resume/old-mode validation"),
                   provenance_conflict="s2-gamma80_1113b seed10/11 absent; old confirmed export explicitly points to non-b sources, not substituted")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(groups=groups, missing=missing, anomalies=anomalies), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
