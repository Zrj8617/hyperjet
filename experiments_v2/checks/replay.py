"""重放 S1/S2 checkpoint，记录飞行、放置与固定评估指标。"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from environment_v2.settings import load_settings
from environment_v2.simulator import Simulator
from experiments_v2.runs.metrics import (
    EpisodeMetrics, FlightStats, direction_cosines, summarize,
)
from methods_v2.baselines.policies import choose_heft, choose_heft_uav, follow_users
from methods_v2.ers import ERS
from methods_v2.mappo.features import FeatureBuilder
from methods_v2.mappo.policy import Policy, checkpoint_args
from methods_v2.mappo.reward import compute_reward


def load_policy(checkpoint_path, settings, router):
    """按 checkpoint 保存的有效参数建立单 actor 或双 actor 策略。"""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args = checkpoint_args(checkpoint["args"])
    builder = FeatureBuilder(settings, ERS(router, settings), args.user_info)
    policy = Policy(builder, args)
    if policy.joint:
        policy.flight_actor.load_state_dict(checkpoint["flight_actor"])
        policy.placement_actor.load_state_dict(checkpoint["placement_actor"])
        policy.flight_actor.eval()
        policy.placement_actor.eval()
    else:
        policy.actor.load_state_dict(checkpoint["actor"])
        policy.actor.eval()
    policy.critic.load_state_dict(checkpoint["critic"])
    policy.critic.eval()
    return policy, args


def checkpoint_label(path):
    """用实验、种子和更新编号生成不冲突的标签。"""
    return f"{path.parents[2].name}_{path.parents[1].name}_{path.stem}"


def flight_mean(policy, features):
    """读取飞行 actor 输出的五架 UAV 未裁剪均值。"""
    actor = policy.flight_actor if policy.joint else policy.actor
    with torch.no_grad():
        return actor(torch.from_numpy(features.observations)).mean.numpy()


def pair_distances(positions):
    """计算 UAV 两两水平距离。"""
    values = [np.linalg.norm(positions[left, :2] - positions[right, :2])
              for left in range(len(positions)) for right in range(left + 1, len(positions))]
    return float(np.min(values)), float(np.mean(values))


def placement_decision_rows(features, sample):
    """按任务特征原顺序记录放置 actor 的确定性选择。"""
    actions = np.asarray(sample["placements"]).reshape(-1)
    rows = []
    for key, action in zip(features.keys, actions):
        candidate = int(action)
        rows.append({
            "task": str(key),
            "candidate_index": candidate,
            "execution_node": None if candidate == 0 else candidate - 1,
        })
    return rows


def summarize_case(
    label, log_std, slot_rows, metrics, final_positions, hotspots, flight_segments,
    flight_mode, placement_mode,
):
    """汇总一个 checkpoint 的固定评估回合。"""
    action_field = "flight_mean" if flight_mode == "actor" else "environment_action"
    means = np.asarray([[uav[action_field] for uav in row["uavs"]] for row in slot_rows])
    cosine_by_uav = []
    all_cosines = []
    for uav in range(means.shape[1]):
        values = [row["uavs"][uav]["flight_user_cosine"] for row in slot_rows
                  if row["uavs"][uav]["flight_user_cosine"] is not None]
        cosine_by_uav.append(float(np.mean(values)) if values else None)
        all_cosines.extend(values)
    early = [row for row in slot_rows if row["slot"] < 50]
    late = [row for row in slot_rows if row["slot"] >= 150]
    episode = summarize(metrics)

    def covered_share(rows):
        total = sum(row["new_dags"] for row in rows)
        return sum(row["covered_dags"] for row in rows) / total

    return {
        "checkpoint": label,
        "hotspots": hotspots,
        "flight_segments": flight_segments,
        "flight": flight_mode,
        "placement": placement_mode,
        **({"log_std_by_uav": log_std.tolist(), "std_by_uav": np.exp(log_std).tolist(),
            "mean_flight_by_uav": means.mean(axis=0).tolist()} if flight_mode == "actor" else
           {"mean_follow_action_by_uav": means.mean(axis=0).tolist()}),
        "flight_user_cosine_by_uav": cosine_by_uav,
        "flight_user_cosine": float(np.mean(all_cosines)),
        "out_of_bounds_uav_slot_share": float(np.mean([
            uav["out_of_bounds"] for row in slot_rows for uav in row["uavs"]
        ])),
        "boundary_lt_30m_uav_slot_share": float(np.mean([
            uav["boundary_distance_m"] < 30 for row in slot_rows for uav in row["uavs"]
        ])),
        "final_positions": final_positions[:, :2].tolist(),
        "pair_distance_m_first50": float(np.mean([row["pair_mean_distance_m"] for row in early])),
        "pair_distance_m_last50": float(np.mean([row["pair_mean_distance_m"] for row in late])),
        "covered_share_first50": covered_share(early),
        "covered_share_last50": covered_share(late),
        "covered": {"on_time_rate": episode["covered_on_time_rate"],
                    "average_delay_s": episode["covered_average_delay_s"]},
        "uncovered": {"on_time_rate": episode["uncovered_on_time_rate"],
                      "average_delay_s": episode["uncovered_average_delay_s"]},
        "task_placement_share": {
            "ue": episode["covered_task_ue_share"],
            "self": episode["covered_task_manager_share"],
            "neighbor": episode["covered_task_neighbor_share"],
        },
        "episode": episode,
    }


def run_case(settings, policy, args, label, episodes, raw_stream):
    """确定性重放评估集，并写全部 episode 的逐时隙记录。"""
    simulator = Simulator(settings)
    builder = FeatureBuilder(settings, ERS(simulator.router, settings), args.user_info)
    metrics, flight_metrics, slot_rows = [], [], []
    trajectory, ue_frames = [], {}
    hotspots = final_positions = None
    episodes = list(episodes)
    selected_episode = episodes[0]
    for episode in episodes:
        snapshot = simulator.reset(1, episode)
        flight_rng = np.random.default_rng(np.random.SeedSequence([1, episode, 101]))
        episode_metrics = EpisodeMetrics()
        episode_flight = FlightStats(
            settings, simulator.region.centers, simulator.region.radius_m,
        )
        if episode == selected_episode:
            hotspots = {
                "centers": simulator.region.centers.tolist(),
                "radius_m": simulator.region.radius_m,
            }
        while snapshot is not None:
            positions = snapshot.uav_positions.copy()
            if episode == selected_episode:
                trajectory.append(positions[:, :2].copy())
                if snapshot.slot in (0, settings.scheduling.arrival_slots - 1):
                    ue_frames[snapshot.slot] = snapshot.ue_positions[:, :2].copy()
            features = builder.build(snapshot)
            action, sample, _ = policy.act(features, None, deterministic=True)
            if policy.joint:
                flight, placements = action
                means = sample["flight"]
            elif args.flight == "follow":
                flight, placements = follow_users(snapshot, settings, flight_rng), action
                means = flight
            else:
                flight, means = action, sample["flight"]
                placements = {"heft": choose_heft, "heft_uav": choose_heft_uav}[args.placement](snapshot, builder.ers)
            cosines = direction_cosines(snapshot, means)
            candidate = (
                positions[:, :2]
                + flight * settings.uav.max_speed * settings.uav.flight_duration_s
            )
            out_of_bounds = (
                (candidate < 0) | (candidate > settings.region.side_length_m)
            ).any(axis=1)
            pair_min, pair_mean = pair_distances(positions)
            associated = [
                int(np.sum((snapshot.manager_uav == uav) & snapshot.coverage[:, uav]))
                for uav in range(settings.uav.count)
            ]
            managed = [
                sum(
                    dag.id in snapshot.candidates
                    and int(snapshot.manager_uav[dag.ue_id]) == uav
                    for dag in snapshot.new_dags
                )
                for uav in range(settings.uav.count)
            ]
            covered_ids = set(snapshot.candidates)
            before = replace(
                snapshot,
                uav_positions=snapshot.uav_positions.copy(),
                ue_positions=snapshot.ue_positions.copy(),
            )
            result, following = simulator.step(flight, placements)
            positions_after = simulator.uav.positions.copy()
            episode_metrics.add(before, result, placements)
            episode_metrics.reward += compute_reward(
                result, settings.scheduling.deadline_s, args.expected_arrivals,
                reward_mode=args.reward_mode, delay_count=args.delay_count,
                flight_energy_ref=args.flight_energy_ref,
            )
            episode_flight.add(before, flight, positions_after)
            distances = np.linalg.norm(
                before.ue_positions[:, None, :2] - simulator.region.centers[None, :, :], axis=2,
            )
            hotspot_membership = distances <= simulator.region.radius_m
            row = {
                "checkpoint": label,
                "seed": 1,
                "episode": episode,
                "slot": before.slot,
                "covered_dags": len(covered_ids),
                "new_dags": len(before.new_dags),
                "pair_min_distance_m": pair_min,
                "pair_mean_distance_m": pair_mean,
                "hotspot_ue_counts": hotspot_membership.sum(axis=0).tolist(),
                "outside_hotspot_ues": int((~hotspot_membership.any(axis=1)).sum()),
                "uavs": [{
                    "uav": uav,
                    "position": positions[uav, :2].tolist(),
                    "position_after": positions_after[uav, :2].tolist(),
                    "boundary_distance_m": float(np.min((
                        positions[uav, 0], positions[uav, 1],
                        settings.region.side_length_m - positions[uav, 0],
                        settings.region.side_length_m - positions[uav, 1],
                    ))),
                    **({"flight_mean": means[uav].tolist(),
                        "sampled_preclip_action": sample["flight"][uav].tolist()}
                       if args.flight == "actor" else {}),
                    "flight_user_cosine": cosines[uav],
                    "environment_action": flight[uav].tolist(),
                    "out_of_bounds": bool(out_of_bounds[uav]),
                    "associated_covered_ues": associated[uav],
                    "managed_dags": managed[uav],
                } for uav in range(settings.uav.count)],
            }
            if args.placement == "actor":
                row["placement_decisions"] = placement_decision_rows(features, sample)
                row["placement_decision_count"] = len(row["placement_decisions"])
            raw_stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            slot_rows.append(row)
            snapshot = following
        metrics.append(episode_metrics)
        flight_metrics.append(episode_flight)
        if episode == selected_episode:
            trajectory.append(simulator.uav.positions[:, :2].copy())
            final_positions = simulator.uav.positions.copy()
    if args.flight == "actor":
        flight_actor = policy.flight_actor if policy.joint else policy.actor
        log_std = flight_actor.log_std_values().detach().numpy()
    else:
        log_std = None
    summary = summarize_case(
        label, log_std, slot_rows, metrics, final_positions, hotspots,
        FlightStats.combine(flight_metrics), args.flight, args.placement,
    )
    summary["selected_episode"] = selected_episode
    summary["episode_metrics"] = [metric.report() for metric in metrics]
    return summary, np.asarray(trajectory), ue_frames


def draw_trajectory(output, label, trajectory, ue_frames, hotspots, side_length):
    """绘制确定性回合的 UAV 轨迹、热点与首末 UE 位置。"""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 7))
    for index, center in enumerate(hotspots["centers"]):
        axis.add_patch(plt.Circle(
            center, hotspots["radius_m"], facecolor="tab:orange", alpha=0.08,
            edgecolor="tab:orange", linestyle="--", linewidth=1.5, zorder=0,
            label=f"Hotspot r={hotspots['radius_m']:.0f} m" if index == 0 else None,
        ))
        axis.scatter(*center, marker="+", s=45, c="tab:orange", zorder=1)
        axis.annotate(f"H{index}", center, xytext=(5, 5), textcoords="offset points",
                      color="tab:orange", fontsize=9)
    axis.scatter(ue_frames[0][:, 0], ue_frames[0][:, 1], s=12, c="0.65", label="UE slot 0")
    last_slot = max(ue_frames)
    axis.scatter(ue_frames[last_slot][:, 0], ue_frames[last_slot][:, 1], s=18, marker="+",
                 c="black", label=f"UE slot {last_slot}")
    for uav in range(trajectory.shape[1]):
        line = axis.plot(trajectory[:, uav, 0], trajectory[:, uav, 1], label=f"UAV {uav}")[0]
        axis.scatter(*trajectory[0, uav], marker="o", s=45, color=line.get_color())
        axis.scatter(*trajectory[-1, uav], marker="X", s=65, color=line.get_color())
    axis.set(xlim=(0, side_length), ylim=(0, side_length), aspect="equal",
             xlabel="x / m", ylabel="y / m", title=label)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    path = output / f"trajectory_{label}.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return str(path)


def print_table(rows):
    """打印每架 UAV 的平均飞行均值与朝向用户的余弦。"""
    print("| checkpoint | mean actor/follow action UAV0..4 | cosine UAV0..4 | overall cosine | covered share | delay/s | on-time |")
    print("|---|---|---|---:|---:|---:|---:|")
    for row in rows:
        means = "; ".join(f"({x:.4f},{y:.4f})" for x, y in row.get("mean_flight_by_uav", row.get("mean_follow_action_by_uav")))
        cosines = ", ".join("n/a" if value is None else f"{value:.4f}"
                            for value in row["flight_user_cosine_by_uav"])
        episode = row["episode"]
        print(f"| {row['checkpoint']} | {means} | {cosines} | {row['flight_user_cosine']:.4f} | "
              f"{episode['covered_share']:.4f} | {episode['average_delay_s']:.4f} | "
              f"{episode['on_time_rate']:.4f} |")


def main():
    """一次重放多个最终 checkpoint，并按来源实验覆盖检查目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config")
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--episodes", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--plot-seed", type=int, default=10)
    options = parser.parse_args()
    output_root = PROJECT_ROOT / "output/checks/replay"
    output_root.mkdir(parents=True, exist_ok=True)
    settings = load_settings(options.config)
    simulator = Simulator(settings)
    groups = {}
    for checkpoint_path in options.checkpoint:
        groups.setdefault(checkpoint_path.parents[2].name, []).append(checkpoint_path)
    all_summaries, paths = [], []
    for experiment, checkpoint_paths in groups.items():
        output = output_root / experiment
        if output.exists():
            shutil.rmtree(output)
        output.mkdir(parents=True)
        raw_path = output / "slot_records.jsonl"
        summaries, plots = [], {}
        with raw_path.open("w", encoding="utf-8") as raw_stream:
            for checkpoint_path in checkpoint_paths:
                label = checkpoint_label(checkpoint_path)
                policy, args = load_policy(checkpoint_path, settings, simulator.router)
                # 训练内的确定性评估在采样 worker 中固定使用一个线程；重放保持相同。
                torch.set_num_threads(1)
                summary, trajectory, ue_frames = run_case(
                    settings, policy, args, label, options.episodes, raw_stream,
                )
                summaries.append(summary)
                if (
                    checkpoint_path.parents[1].name == f"seed{options.plot_seed}"
                ):
                    plots[label] = draw_trajectory(
                        output, label, trajectory, ue_frames,
                        summary["hotspots"], settings.region.side_length_m,
                    )
        summary_path = output / "summary.json"
        summary_path.write_text(json.dumps(
            {"name": experiment, "episodes": options.episodes, "summaries": summaries,
             "plots": plots, "raw_records": str(raw_path)},
            ensure_ascii=False, indent=2,
        ), encoding="utf-8")
        all_summaries.extend(summaries)
        paths.append((raw_path, summary_path, plots))
    print_table(all_summaries)
    for raw_path, summary_path, plots in paths:
        print(f"raw={raw_path}")
        print(f"summary={summary_path}")
        for path in plots.values():
            print(f"plot={path}")


if __name__ == "__main__":
    main()
