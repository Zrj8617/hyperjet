"""固定局部输入，检查他方卸载分配对单任务迁移收益的影响。"""

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments_v2.checks.placement_probe import load_module

SOURCE = ROOT / "output/checks/placement_probe_1201/frozen.json"
OUT = ROOT / "output/checks/placement_context_1202"
DRAWS = 8


def save_json(path, value):
    """保存本检查的原始分配、收益及进度。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def initialize_check():
    """每个单线程进程加载一次旧冻结模型。"""
    global diag, ctx
    diag = load_module("context_diag", ROOT / "output/checks/placement_diag_1130/diag.py")
    diag.initialize()
    ctx = diag.context("G0")


def check_state(reference):
    """保持一个状态和本机分配不变，仅采样他方背景分配。"""
    started = time.time()
    episode, slot = reference["episode"], reference["slot"]
    path = diag.FLOOR / f"snapshots/G0/episode{episode}.pkl"
    with path.open("rb") as stream:
        frozen = pickle.load(stream)
    item = next(item for item in frozen["samples"] if item["slot"] == slot)
    snapshot, base = item["snapshot"], item["hh"]
    evaluator = diag.floor.SlotEvaluator(frozen["settings"], snapshot)
    baseline_error = abs(evaluator.score(base) - reference["baseline_s"])
    assert baseline_error < 1e-9
    builder, policy = ctx["builder"], ctx["policy"]
    features = builder.build(snapshot)
    graph_builder = diag.train.GraphBuilder(ctx["settings"], builder.ers, ctx["args"].hypergraph)
    graph_inputs = diag.train.build_graph_inputs(snapshot, features, graph_builder)
    flight_inputs = diag.train.build_flight_inputs(snapshot, features, graph_builder)
    observed = []
    hook = policy.placement_actor.register_forward_hook(lambda module, inputs, output: observed.append(output.probs.detach().numpy().copy()))
    with torch.inference_mode():
        action, _, _ = policy.act(features, None, deterministic=True, graph_inputs=graph_inputs, **flight_inputs)
    assert dict(action[1]) == base
    order = np.concatenate(graph_inputs["slot_task_indices"])
    probabilities = observed[0][np.argsort(order)]
    by_key = dict(zip(features.keys, range(len(features.keys))))
    moves = [move for move in reference["single"] if move["neighbor"] and move["gain_s"] > 0]
    probability_error = max(abs(float(probabilities[by_key[move["dag"], move["task"]], move["target"] + 1])
                                - move["probability"]) for move in moves)
    assert probability_error < 1e-6
    owners = sorted({int(features.owners[by_key[move["dag"], move["task"]]]) for move in moves})
    draws = []
    for draw in range(DRAWS):
        seed = int(np.random.SeedSequence([1202, episode, slot, draw]).generate_state(1, dtype=np.uint64)[0])
        generator = torch.Generator().manual_seed(seed)
        choices = torch.multinomial(torch.from_numpy(probabilities), 1, generator=generator).numpy().ravel()
        assignment = {key: None if choice == 0 else int(choice - 1)
                      for key, choice in zip(features.keys, choices)}
        assert all(node in snapshot.candidates[key[0]] for key, node in assignment.items())
        draws.append(assignment)
    backgrounds = {}
    background_rows = []
    for owner in owners:
        for draw, sampled in enumerate(draws):
            background = dict(base)
            background.update({key: sampled[key] for key, manager in zip(features.keys, features.owners)
                               if manager != owner})
            score = evaluator.score(background)
            backgrounds[owner, draw] = (background, score)
            background_rows.append(dict(owner=owner, draw=draw, baseline_s=score,
                                        changed_tasks=sum(background[key] != base[key] for key in base),
                                        assignment=[[list(key), node] for key, node in background.items()]))
    results = []
    for move in moves:
        key = move["dag"], move["task"]
        owner = int(features.owners[by_key[key]])
        gains = []
        for draw in range(DRAWS):
            background, baseline = backgrounds[owner, draw]
            assert background[key] == base[key]
            trial = dict(background)
            trial[key] = move["target"]
            gains.append(float(baseline - evaluator.score(trial)))
        results.append(dict(**move, owner=owner, source=base[key], gains_s=gains,
                            mean_gain_s=float(np.mean(gains)), gain_std_s=float(np.std(gains)),
                            positive_draws=sum(gain > 0 for gain in gains),
                            negative_draws=sum(gain < 0 for gain in gains),
                            min_gain_s=min(gains), max_gain_s=max(gains)))
    following = builder.build(snapshot)
    assert all(np.array_equal(getattr(features, field), getattr(following, field))
               for field in ("observations", "task_features", "available_actions", "owners"))
    assert features.keys == following.keys
    with torch.inference_mode():
        policy.act(features, None, deterministic=True, graph_inputs=graph_inputs, **flight_inputs)
    hook.remove()
    distribution_error = float(np.abs(observed[0] - observed[1]).max())
    assert distribution_error == 0
    return dict(episode=episode, slot=slot, snapshot=str(path), moves=results,
                backgrounds=background_rows, baseline_error=baseline_error,
                probability_reference_error=probability_error, distribution_error=distribution_error,
                input_equal=True, legal_candidates=True, evaluations=evaluator.evaluations,
                elapsed_s=time.time() - started)


def summarize_moves(moves):
    """按任务—候选尝试计数，不累加独立收益。"""
    return dict(trials=len(moves), with_negative_background=sum(move["negative_draws"] > 0 for move in moves),
                mean_positive=sum(move["mean_gain_s"] > 0 for move in moves),
                mean_negative=sum(move["mean_gain_s"] < 0 for move in moves),
                positive_in_all_draws=sum(move["positive_draws"] == DRAWS for move in moves),
                negative_in_all_draws=sum(move["negative_draws"] == DRAWS for move in moves),
                positive_draw_histogram={str(count): sum(move["positive_draws"] == count for move in moves)
                                         for count in range(DRAWS + 1)})


def main():
    """两个单线程CPU进程计算，主进程独占写入检查目录。"""
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = {name: subprocess.check_output(["git", "-c", "core.autocrlf=true", *command], cwd=ROOT, text=True)
                for name, command in (("branch", ["branch", "--show-current"]),
                                      ("head", ["rev-parse", "HEAD"]),
                                      ("status", ["status", "--short"]))}
    baseline.update(command=[sys.executable, "-B", *sys.argv], started=started,
                    started_beijing=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                    workers=2, threads_per_worker=1, draws=DRAWS, source=str(SOURCE),
                    checkpoint=str(ROOT / "output/runs/s3-hgnn-hgnn-mlp-gamma50_1127/seed10/checkpoints/checkpoint_0200.pt"))
    save_json(OUT / "baseline.json", baseline)
    references = json.loads(SOURCE.read_text())
    assert len(references) == 20
    rows = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn"), initializer=initialize_check) as executor:
        futures = [executor.submit(check_state, reference) for reference in references]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            save_json(OUT / "states.json", sorted(rows, key=lambda row: (row["episode"], row["slot"])))
            print(json.dumps(dict(completed=len(rows), states=len(references), episode=row["episode"],
                                  slot=row["slot"], trials=len(row["moves"]), evaluations=row["evaluations"],
                                  elapsed_s=row["elapsed_s"], baseline_error=row["baseline_error"],
                                  distribution_error=row["distribution_error"])), flush=True)
    moves = [dict(move, episode=row["episode"], slot=row["slot"]) for row in rows for move in row["moves"]]
    assert len(moves) == 950
    examples = sorted([move for move in moves if move["negative_draws"] > 0], key=lambda move: move["min_gain_s"])[:10]
    summary = dict(states=len(rows), draws=DRAWS, checkpoint_update=200, training_seed=10,
                   evaluation_seed=1, all=summarize_moves(moves),
                   low_probability=summarize_moves([move for move in moves if move["probability"] < .01]),
                   states_with_reversal=sum(any(move["negative_draws"] > 0 for move in row["moves"]) for row in rows),
                   baseline_max_error=max(row["baseline_error"] for row in rows),
                   probability_max_error=max(row["probability_reference_error"] for row in rows),
                   distribution_max_error=max(row["distribution_error"] for row in rows),
                   all_inputs_equal=all(row["input_equal"] for row in rows),
                   all_candidates_legal=all(row["legal_candidates"] for row in rows),
                   evaluations=sum(row["evaluations"] for row in rows), examples=examples,
                   elapsed_s=time.time() - started,
                   scope="旧HHM checkpoint200、原20冻结状态和950个原改善尝试；只改变其他管理机按原概率采样的分配，本机其他分配固定。8背景的样本均值不是已知真实期望。背景收益反转证明交互敏感性，不证明当前Actor无法作期望收益决策、缺少静态观测或必须增加通信；未训练、未改奖励/输入/环境/接力，不外推到checkpoint400或其他种子。")
    save_json(OUT / "summary.json", summary)
    print("finished", summary["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
