"""核对时延与飞行能耗奖励，准备四路接力并运行短规模验收。"""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import torch

SOURCE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE))

from experiments_v2.runs import relay, train
from environment_v2.runtime.slot_result import CompletedDAG, SlotResult, TimedOutDAG
from methods_v2.mappo.policy import checkpoint_args
from methods_v2.mappo.reward import compute_reward, compute_reward_terms

CASES = (
    ("HHM50", "hgnn", "hgnn", "mlp", 0.5, 23),
    ("HHM99", "hgnn", "hgnn", "mlp", 0.99, 23),
    ("MMM50", "mlp", "mlp", "mlp", 0.5, 15),
    ("HHH50", "hgnn", "hgnn", "hgnn", 0.5, 27),
)


def write_method(path, values):
    """复用正式序列化入口保存标量和超图配置。"""
    lines = []
    for name, value in values.items():
        if name != "hypergraph":
            lines.extend(("# 本实验实际方法参数。", f"{name} = {train.toml_value(value)}"))
    lines.extend(("[hypergraph]", "# 是否使用成员角色嵌入。",
                  f'use_role_embedding = {train.toml_value(values["hypergraph"]["use_role_embedding"])}',
                  "[hypergraph.hyperedges]"))
    for name, value in values["hypergraph"]["hyperedges"].items():
        lines.extend(("# 是否使用该类超边。", f"{name} = {train.toml_value(value)}"))
    path.write_text("\n".join(lines) + "\n")


def prepare(root, standalone=False, capacity=4, gpus=None, stamp=None):
    """从配置准备四路计划，独立服务器可直接运行而不等待旧队列。"""
    output = root / "output/runs/energy_1202"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    old = root / "output/runs/observation_1202"
    if standalone:
        values = tomllib.loads((root / "config/methods/mappo.toml").read_text())
        original = dict(reference_args=vars(checkpoint_args(values)), gpus=gpus,
                        memory_reserve_bytes=20 * 2**30, gpu_free_mb=6144,
                        reference_checkpoint=None)
        config = root / "config"
    else:
        original = json.loads((old / "queue.json").read_text())
        config = old / "config"
    shutil.copytree(config, output / "config", ignore=shutil.ignore_patterns("methods"))
    (output / "methods").mkdir()
    python = sys.executable
    fixed_name = stamp is not None
    stamp = stamp or datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%m%d")
    jobs, differences = [], {}
    for code, flight, placement, critic, gamma, memory in CASES:
        values = vars(checkpoint_args(original["reference_args"])).copy()
        values.update(flight_encoder=flight, placement_actor=placement, critic=critic,
                      gamma=gamma, observation_mode="train", reward_mode="energy",
                      delay_count=60.0, flight_energy_ref=960.0, train_seed=10,
                      flight="actor", placement="actor", user_info="full",
                      flight_actor="shared", episodes_per_update=32, rollout_workers=32,
                      evaluation_seed=1, evaluation_episodes=10, evaluation_interval=10,
                      placement_direct_obs=False, hgnn_relation_split=False,
                      hgnn_relation_nonlinear=False, device="cuda")
        differences[code] = {key: [original["reference_args"].get(key), value]
                             for key, value in values.items()
                             if original["reference_args"].get(key) != value}
        method = output / f"methods/{code}.toml"
        write_method(method, values)
        label = "50" if gamma == 0.5 else "99"
        name = f"s3-{flight}-{placement}-{critic}-energy-gamma{label}_{stamp}"
        target = root / "output/runs" / name
        jobs.append(dict(
            code=code, mode="energy", architecture=flight[0] + placement[0] + critic[0],
            name=name, fixed_name=fixed_name, seed=10, status="queued", output=str(target),
            command=[python, "-B", str(SOURCE / "experiments_v2/runs/train.py"), "train",
                     "--name", name, "--output", str(target), "--updates", "200", "--seed", "10",
                     "--config", str(output / "config"), "--method-config", str(method), "--device", "cuda"],
            log=str(output / f"{code}.log"), expected_memory_bytes=memory * 2**30,
            plot_command=[python, "-B", str(SOURCE / "experiments_v2/runs/plot.py"),
                          "--run", str(target), "--seed", "10", "--max-update", "200",
                          "--output", str(target / "figures/seed10")],
            summary_plot_command=[python, "-B", str(SOURCE / "experiments_v2/runs/plot.py"),
                                  "--run", str(target), "--seed", "10", "--max-update", "200",
                                  "--output", str(target / "figures/summary")],
            pid=None, gpu=None, latest_update=0,
        ))
    plan = dict(capacity=capacity, gpus=gpus if gpus is not None else original["gpus"],
                memory_reserve_bytes=original["memory_reserve_bytes"],
                gpu_free_mb=original["gpu_free_mb"],
                launch_together=True,
                jobs=jobs, reference=None, target_updates=200,
                config_source=original["reference_checkpoint"], config_differences=differences,
                groups=[dict(mode="energy", command=[
                    python, "-B", str(SOURCE / "experiments_v2/runs/plot.py"),
                    "--run", *[job["output"] for job in jobs], "--seed", "10", "--max-update", "200",
                    "--output", str(output / "figures/summary"),
                ])])
    if not standalone:
        plan["after"] = str(old / "state.json")
    else:
        plan["config_source"] = str(root / "config")
    (output / "queue.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    print(json.dumps(dict(prepared=str(output), differences=differences), ensure_ascii=False), flush=True)


def verify(root):
    """核对奖励算术、旧默认及前置失败和完成两条派发路径。"""
    output = root / "output/checks/energy_1202"
    output.mkdir(parents=True, exist_ok=True)
    result = SimpleNamespace(invalid_placements=0, completed_dags=(
        SimpleNamespace(finish_time_s=1.0, arrival_time_s=0.0),),
        timed_out_dags=(SimpleNamespace(finish_time_s=2.0, arrival_time_s=0.0),),
        flight_energy_j=480.0)
    legacy = compute_reward(result, 1.0, 19.5)
    energy = compute_reward(result, 1.0, 19.5, reward_mode="energy")
    assert legacy == -3.0 / 19.5
    assert math.isclose(energy, -0.275, abs_tol=1e-15)
    result.completed_dags = result.timed_out_dags = ()
    assert compute_reward(result, 1.0, 19.5, reward_mode="energy") == -0.25
    old_args = checkpoint_args({})
    assert (old_args.reward_mode, old_args.delay_count, old_args.flight_energy_ref) == ("delay", 60.0, 960.0)
    dependency = output / "dependency.json"
    events = []
    dependency.write_text(json.dumps(dict(phase="completed", jobs=[dict(status="completed")], dispatch_stopped=False)))
    state = {}
    assert relay.wait_for_previous(dict(after=str(dependency)), state, lambda: None,
                                   lambda kind, **fields: events.append(kind))
    dependency.write_text(json.dumps(dict(phase="stopped", jobs=[dict(status="failed")], dispatch_stopped=True)))
    assert not relay.wait_for_previous(dict(after=str(dependency)), state, lambda: None,
                                       lambda kind, **fields: events.append(kind))
    assert state["dispatch_stopped"] and state["phase"] == "dependency_failed"
    summary = dict(old_reward=legacy, energy_reward=energy, no_dag_reward=-0.25,
                   defaults_preserved=True, dependency_events=events)
    (output / "verified.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def smoke(root, gpu=None):
    """四种正式组合各跑一次小批CUDA更新和固定评估。"""
    output = root / "output/checks/energy_1202"
    plan = json.loads((root / "output/runs/energy_1202/queue.json").read_text())
    results = []
    for job in plan["jobs"]:
        target = output / "smoke" / job["code"]
        target.mkdir(parents=True, exist_ok=False)
        method = Path(job["command"][job["command"].index("--method-config") + 1])
        values = tomllib.loads(method.read_text())
        values.update(evaluation_interval=1, evaluation_episodes=2)
        smoke_method = target / "mappo.toml"
        write_method(smoke_method, values)
        command = list(job["command"])
        command[command.index("--updates") + 1] = "1"
        command[command.index("--output") + 1] = str(target)
        command[command.index("--method-config") + 1] = str(smoke_method)
        command.extend(("--episodes-per-update", "2", "--rollout-workers", "2"))
        with (target / "run.log").open("w") as log:
            process = subprocess.run(command, cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(plan["gpus"][0] if gpu is None else gpu), OMP_NUM_THREADS="1",
                                              OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                                              PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1"))
        assert process.returncode == 0, (job["code"], str(target / "run.log"))
        rows = [json.loads(line) for line in (target / "seed10/metrics.jsonl").read_text().splitlines()]
        errors = []
        for row in rows:
            if row["kind"] in ("train_episode", "evaluation_episode"):
                expected = -0.5 * (row["total_delay_s"] / 60.0 + row["flight_energy_j"] / 960.0)
                errors.append(abs(row["episode_return"] - expected))
                assert row["invalid_placements"] == 0
        assert errors and max(errors) < 1e-9
        checkpoint = torch.load(target / "seed10/checkpoints/checkpoint_0001.pt",
                                map_location="cpu", weights_only=False)
        args = checkpoint_args(checkpoint["args"])
        assert (args.reward_mode, args.delay_count, args.flight_energy_ref) == ("energy", 60.0, 960.0)
        assert args.gamma == values["gamma"] and args.observation_mode == "train"
        update = next(row for row in rows if row["kind"] == "update")
        assert all(math.isfinite(update[name]) for name in (
            "value_loss", "flight_policy_loss", "placement_policy_loss", "critic_grad_norm"))
        assert any(row["kind"] == "evaluation" and row["update"] == 1 for row in rows)
        results.append(dict(code=job["code"], returncode=process.returncode,
                            reward_error=max(errors), update_seconds=update["elapsed_s"],
                            saved_reward_mode=args.reward_mode, gamma=args.gamma, output=str(target)))
        (output / "smoke.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)


def check_cross_slot(root):
    """核对五项手算、同刻回传未到和旧任务在收尾结算。"""
    from environment_v2.settings import load_settings
    from experiments_v2.checks.slot_runtime import make_dag, make_runtime, step

    result = SlotResult(
        offers=(), completed_dags=(CompletedDAG(0, 3., 6.),),
        timed_out_dags=(TimedOutDAG(1, 3., 6.),),
        compute_energy_j=0., tx_energy_j=0., return_energy_j=0., flight_energy_j=480.,
        invalid_placements=0, finished_tasks=2, active_dags=0, done=False,
    )
    fields = ("delay_reward", "energy_reward", "completion_reward", "timeout_reward", "task_reward")

    def compare(name, physical, expected, total):
        terms = compute_reward_terms(physical, 1., 19.5, reward_mode="cross_slot")
        actual = [getattr(terms, field) for field in fields]
        assert actual == expected and math.isclose(terms.total, total, abs_tol=1e-12)
        return dict(case=name, arrivals=len(physical.offers), expected=expected,
                    actual=actual, expected_total=total, actual_total=terms.total, **asdict(terms))

    cases = [compare("五项手算，旧 DAG 无新到达", result, [-.05, -.25, 2., -4., .25], -2.05)]
    flight = replace(result, completed_dags=(), timed_out_dags=(), finished_tasks=0)
    cases.append(compare("仅飞行能耗", flight, [0., -.25, 0., 0., 0.], -.25))

    settings = load_settings(root / "config")
    runtime = make_runtime(settings, [[0, 0, 0]], [[0, 0, 100]], returns=True)
    freq = settings.uav.cpu_frequency_hz
    dag = make_dag(2, 0., 3., [2.75 * freq], inputs=[6.], outputs=[240.])
    runtime.admit([(dag, 0)], [((2, 0), 0)])
    step(runtime, 1.)
    step(runtime, 2.)
    step(runtime, 3.)
    expired, = runtime.expired
    assert expired.tasks[0].finish_time_s == expired.settled_time_s == 3.
    assert expired.finish_time_s is None and not runtime.completed and runtime.return_energy_j == 0.
    tie = replace(flight, timed_out_dags=(TimedOutDAG(2, 0., expired.settled_time_s),),
                  finished_tasks=runtime.finished_tasks)
    cases.append(compare("恰到期算完，回传未到", tie, [-.025, -.25, 0., -4., .125], -4.15))
    invalid = replace(result, invalid_placements=1)
    try:
        compute_reward(invalid, 1., 19.5, reward_mode="cross_slot")
    except ValueError as error:
        assert str(error) == "invalid_placements=1"
    else:
        raise AssertionError("非法分配未报错")
    historical = SimpleNamespace(invalid_placements=0, completed_dags=(CompletedDAG(0, 0., 1.),),
                                 timed_out_dags=(SimpleNamespace(arrival_time_s=0., finish_time_s=2.),),
                                 flight_energy_j=480.)
    legacy = {mode: compute_reward(historical, 1., 19.5, reward_mode=mode)
              for mode in ("delay", "energy")}
    assert legacy == {"delay": -3. / 19.5, "energy": -.275}
    report = dict(cases=cases, legacy=legacy, invalid_raises=True)
    output = root / "output/checks/energy"
    output.mkdir(parents=True, exist_ok=True)
    (output / "reward.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify", "smoke", "cross-slot"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--standalone", action="store_true", help="不依赖原服务器的前置实验目录")
    parser.add_argument("--capacity", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--gpus", type=int, nargs="+", help="实际可用物理GPU编号")
    parser.add_argument("--stamp", help="固定本组目录月日，真实启动时间另记日志")
    parser.add_argument("--gpu", type=int, help="短规模验收使用的物理GPU编号")
    options = parser.parse_args()
    if options.command == "prepare":
        if options.standalone and options.gpus is None:
            parser.error("独立准备需用--gpus指定本机可用GPU")
        prepare(options.root, options.standalone, options.capacity, options.gpus, options.stamp)
    elif options.command == "smoke":
        smoke(options.root, options.gpu)
    elif options.command == "cross-slot":
        check_cross_slot(options.root)
    else:
        verify(options.root)
