"""核对冻结飞行策略的均值、动作裁剪和实际位移。"""

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments_v2.runs import train
from environment_v2.settings import load_settings
from methods_v2.learning.distributions import FixedCategorical, FixedNormal
from methods_v2.mappo.policy import Policy, checkpoint_args

RUN = ROOT / "output/runs/s3-hgnn-hgnn-mlp-gamma50_1130"
SOURCE = RUN / "seed10/checkpoints/checkpoint_0400.pt"
OUT = ROOT / "output/checks/flight_motion_1202"
SCALES = (1.0, 0.5, 0.25)
context = {}


def save_json(path, value):
    """保存原始计数及汇总。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False, default=lambda item: item.item()), encoding="utf-8")


def initialize_check():
    """每个单线程进程加载一次冻结模型并安装观测钩子。"""
    global actor_states, critic_state, original_std, original_step, original_act
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checkpoint = torch.load(SOURCE, map_location="cpu", weights_only=False)
    settings = load_settings(RUN / "config")
    train.initialize_worker(settings, checkpoint_args(checkpoint["args"]))
    actor_states = tuple({key: value.numpy() for key, value in checkpoint[name].items()}
                         for name in ("flight_actor", "placement_actor"))
    critic_state = {key: value.numpy() for key, value in checkpoint["critic"].items()}
    original_std = np.exp(checkpoint["flight_actor"]["flight.log_std"].numpy())
    original_act = Policy.act
    Policy.act = record_act
    FixedNormal.sample = sample_flight
    FixedNormal.mode = select_mean
    FixedCategorical.sample = sample_placement
    simulator = train.worker_state[0]
    original_step = simulator.step
    simulator.step = record_step


def record_act(instance, features, *args, **kwargs):
    """记录任务键，保持原始策略调用。"""
    context["features"] = features
    return original_act(instance, features, *args, **kwargs)


def sample_flight(distribution, generator):
    """沿用三档检查的标准噪声并记录裁剪前动作。"""
    slot = train.worker_state[0].snapshot.slot
    value = distribution.mean + distribution.stddev * context["scale"] * context["noise"][slot]
    context["means"].append(distribution.mean.detach().numpy().copy())
    context["raw"].append(value.detach().numpy().copy())
    return value


def select_mean(distribution):
    """正常确定性评估仍取高斯均值。"""
    value = distribution.mean
    context["means"].append(value.detach().numpy().copy())
    context["raw"].append(value.detach().numpy().copy())
    return value


def sample_placement(distribution, generator):
    """复用原三档按任务键配对的Gumbel噪声。"""
    snapshot = train.worker_state[0].snapshot
    dags = {dag.id: dag for dag in snapshot.new_dags}
    keys = context["features"].keys
    users = [dags[dag].ue_id for dag, task in keys]
    tasks = [task for dag, task in keys]
    noise = context["gumbel"][snapshot.slot, users, tasks]
    return (distribution.logits + noise).argmax(dim=-1, keepdim=True)


def record_step(flight, placements):
    """记录真正交给环境的动作及地图约束后的位移。"""
    simulator = train.worker_state[0]
    before = simulator.uav.positions[:, :2].copy()
    candidates = before + flight * simulator.settings.uav.max_speed * simulator.settings.uav.flight_duration_s
    outside = ((candidates < 0) | (candidates > simulator.settings.region.side_length_m)).any(axis=1)
    result = original_step(flight, placements)
    context["actions"].append(flight.copy())
    context["before"].append(before)
    context["after"].append(simulator.uav.positions[:, :2].copy())
    context["outside"].append(outside)
    return result


def run_episode(job):
    """补齐一个真实回合的飞行原始数组，不更新参数。"""
    episode, scale = job
    settings = train.worker_state[0].settings
    rng = np.random.default_rng(np.random.SeedSequence([1, episode, 1202]))
    noise = torch.tensor(rng.standard_normal((200, settings.uav.count, 2)), dtype=torch.float32)
    uniform = rng.random((200, settings.user.count, settings.dag.max_tasks, settings.uav.count + 1))
    context.clear()
    context.update(scale=scale, noise=noise,
                   gumbel=torch.tensor(-np.log(-np.log(uniform)), dtype=torch.float32),
                   means=[], raw=[], actions=[], before=[], after=[], outside=[])
    result = train.collect_episode((1, episode, actor_states, critic_state, scale == 0))
    report = result["metrics"].report()
    arrays = {key: np.stack(context[key])
              for key in ("means", "raw", "actions", "before", "after", "outside")}
    arrays["noise"] = noise.numpy()
    arrays["std"] = original_std
    assert report["invalid_placements"] == 0
    assert np.array_equal(np.clip(arrays["raw"], -1, 1), arrays["actions"])
    reference_name = "deterministic" if scale == 0 else "stochastic"
    rows = json.loads((ROOT / "output/checks/flight_scale_1202/episodes.json").read_text())
    if scale == 0:
        rows = [json.loads(line) for line in (RUN / "seed10/metrics.jsonl").read_text().splitlines()]
        previous = next(row for row in rows if row.get("kind") == "evaluation_episode"
                        and row.get("update") == 400 and row.get("episode") == episode)
    else:
        previous = next(row for row in rows if row["episode"] == episode and row["scale"] == scale)
        assert int((np.abs(arrays["raw"]) > 1).sum()) == previous["clipped_components"]
    keys = ("offers", "completed", "total_delay_s", "covered_offers", "invalid_placements")
    differences = {key: abs(report[key] - previous[key]) for key in keys}
    assert max(differences.values()) < 1e-10, differences
    row = dict(episode=episode, scale=scale, mode=reference_name, metrics=report,
               reference_max_difference=max(differences.values()), elapsed_s=result["elapsed_s"])
    return row, arrays


def summarize_arrays(arrays, settings):
    """按实际计数汇总均值越界、动作上限和实际速度。"""
    means, actions, raw = (arrays[key] for key in ("means", "actions", "raw"))
    speed = np.linalg.norm(arrays["after"] - arrays["before"], axis=-1) / settings.scheduling.slot_duration_s
    outside = arrays["outside"]

    def report(m, a, r, s, o):
        return dict(mean_outside_share=float((np.abs(m) > 1).mean()),
                    mean_outside_by_axis=(np.abs(m) > 1).mean(axis=0).tolist(),
                    mean_abs_by_axis=np.abs(m).mean(axis=0).tolist(),
                    mean_abs_quantiles=np.quantile(np.abs(m), [0.5, 0.9, 0.99, 1]).tolist(),
                    raw_clipped_share=float((np.abs(r) > 1).mean()),
                    action_at_limit_share=float((np.abs(a) == 1).mean()),
                    both_axes_at_limit_share=float((np.abs(a) == 1).all(axis=-1).mean()),
                    requested_speed_mps=float((np.linalg.norm(a, axis=-1) * settings.uav.max_speed).mean()),
                    actual_speed_mps=float(s.mean()), map_rejection_share=float(o.mean()))

    total = report(means.reshape(-1, 2), actions.reshape(-1, 2), raw.reshape(-1, 2),
                   speed.ravel(), outside.ravel())
    total["per_uav"] = [dict(uav=uav, **report(means[:, uav], actions[:, uav], raw[:, uav],
                                              speed[:, uav], outside[:, uav]))
                        for uav in range(settings.uav.count)]
    total["components"] = int(means.size)
    if arrays["scale"] > 0:
        # 固定观测与标准噪声，只改变同一次决策的采样幅度。
        original = np.clip(means + arrays["std"] * arrays["noise"], -1, 1)
        total["same_state"] = {}
        for scale in SCALES[1:]:
            smaller = np.clip(means + arrays["std"] * scale * arrays["noise"], -1, 1)
            delta = np.abs(smaller - original)
            total["same_state"][str(scale)] = dict(
                unchanged_component_share=float((smaller == original).mean()),
                component_mean_abs_difference=float(delta.mean()),
                action_mean_l2_difference=float(np.linalg.norm(smaller - original, axis=-1).mean()),
                sign_flip_share=float((np.sign(smaller) != np.sign(original)).mean()),
                component_difference_quantiles=np.quantile(delta, [0.5, 0.9, 0.99, 1]).tolist())
    return total


def main():
    """最多两个单线程采样进程，主进程独占写入检查目录。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = {key: subprocess.check_output(["git", "-c", "core.autocrlf=true", *command],
                                             cwd=ROOT, text=True)
                for key, command in (("branch", ["branch", "--show-current"]),
                                     ("head", ["rev-parse", "HEAD"]),
                                     ("status", ["status", "--short"]))}
    baseline.update(command=sys.argv, source=str(SOURCE), workers=args.workers,
                    threads_per_worker=1, started=time.time())
    save_json(OUT / "baseline.json", baseline)
    rows = []
    all_arrays = {scale: [] for scale in (*SCALES, 0)}
    jobs = [(episode, scale) for episode in range(10) for scale in (*SCALES, 0)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=initialize_check) as executor:
        futures = [executor.submit(run_episode, job) for job in jobs]
        for future in as_completed(futures):
            row, arrays = future.result()
            scale = row["scale"]
            label = "deterministic" if scale == 0 else str(scale)
            np.savez_compressed(OUT / f"ep{row['episode']}_{label}.npz", **arrays)
            all_arrays[scale].append(arrays)
            rows.append(row)
            save_json(OUT / "episodes.json", sorted(rows, key=lambda item: (item["episode"], -item["scale"])))
            print(json.dumps(dict(completed=len(rows), episode=row["episode"], mode=label,
                                  reference_difference=row["reference_max_difference"],
                                  elapsed_s=row["elapsed_s"])), flush=True)
    settings = load_settings(RUN / "config")
    summary = dict(source=str(SOURCE), evaluation_seed=1, episodes=list(range(10)), aggregate={})
    for scale, items in all_arrays.items():
        combined = {key: np.concatenate([item[key] for item in items])
                    for key in ("means", "raw", "actions", "before", "after", "outside", "noise")}
        combined.update(std=items[0]["std"], scale=scale)
        label = "deterministic" if scale == 0 else str(scale)
        summary["aggregate"][label] = summarize_arrays(combined, settings)
    summary.update(reference_max_difference=max(row["reference_max_difference"] for row in rows),
                   elapsed_s=time.time() - baseline["started"],
                   scope="冻结模型；三档完整轨迹与原检查逐回合核对，确定性评估与原日志核对；同状态比较不代表缩放后的完整轨迹。未训练、未改环境或默认配置。")
    save_json(OUT / "summary.json", summary)
    print("finished", summary["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
