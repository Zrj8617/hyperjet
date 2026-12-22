"""配对新卸载背景，检查放开本机其他任务后的迁移收益。"""

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from datetime import datetime, timedelta
import json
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
from experiments_v2.checks import context as probe

OUT = ROOT / "output/checks/placement_background_1202"
SOURCE = ROOT / "output/checks/placement_residual_1202/cases.json"
DRAWS = 64
MODES = ("other_only", "all_others")


def save_progress(status, started, completed, total, compute_s, **details):
    """记录真实进度及按已完成比较速度估计的时间。"""
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    remaining = compute_s / completed * (total - completed) if completed else None
    report = dict(status=status, pid=os.getpid(), updated=now.isoformat(), elapsed_s=time.monotonic() - started,
                  completed_comparisons=completed, total_comparisons=total, compute_s=compute_s,
                  estimated_remaining_s=remaining,
                  estimated_finish=(now + timedelta(seconds=remaining)).isoformat() if remaining is not None else None,
                  estimate_basis="已完成配对比较数与纯评分耗时；单线程共享服务器，启动阶段为粗估", **details)
    temporary = OUT / "progress.tmp"
    probe.save_json(temporary, report)
    temporary.replace(OUT / "progress.json")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def summarize_gains(values, dags):
    """汇总有限背景的配对收益，不累加不同候选的改善。"""
    values = np.asarray(values)
    return dict(mean_total_gain_s=float(values.mean()), mean_dag_gain_s=float(values.mean() / dags),
                standard_error_s=float(values.std(ddof=1) / np.sqrt(len(values))),
                positive_draws=int((values > 0).sum()), negative_draws=int((values < 0).sum()),
                min_gain_s=float(values.min()), max_gain_s=float(values.max()))


def prepare_state(reference, moves, diag, ctx):
    """核对冻结状态、原动作和概率，并建立真实评分器。"""
    path = diag.FLOOR / f"snapshots/G0/episode{reference['episode']}.pkl"
    with path.open("rb") as stream:
        frozen = pickle.load(stream)
    item = next(row for row in frozen["samples"] if row["slot"] == reference["slot"])
    snapshot, base = item["snapshot"], item["hh"]
    evaluator = diag.floor.SlotEvaluator(frozen["settings"], snapshot)
    baseline_error = abs(evaluator.score(base) - reference["baseline_s"])
    assert baseline_error < 1e-9
    builder, policy = ctx["builder"], ctx["policy"]
    features = builder.build(snapshot)
    graph_builder = diag.train.GraphBuilder(ctx["settings"], builder.ers, ctx["args"].hypergraph)
    inputs = diag.train.build_graph_inputs(snapshot, features, graph_builder)
    flight = diag.train.build_flight_inputs(snapshot, features, graph_builder)
    observed = []
    hook = policy.placement_actor.register_forward_hook(
        lambda module, args, result: observed.append(result.probs.detach().numpy().copy()))
    with torch.inference_mode():
        action, _, _ = policy.act(features, None, deterministic=True, graph_inputs=inputs, **flight)
    hook.remove()
    assert dict(action[1]) == base
    order = np.concatenate(inputs["slot_task_indices"])
    probabilities = observed[0][np.argsort(order)]
    by_key = dict(zip(features.keys, range(len(features.keys))))
    probability_error = max(abs(float(probabilities[by_key[move["dag"], move["task"]], move["target"] + 1])
                                - move["probability"]) for move in moves)
    assert probability_error < 1e-6
    for move in moves:
        key = move["dag"], move["task"]
        assert base[key] == move["source"] and move["target"] in snapshot.candidates[key[0]]
        assert int(features.owners[by_key[key]]) == move["owner"]
    return snapshot, base, features, probabilities, evaluator, dict(
        baseline_error=baseline_error, probability_error=probability_error, source_snapshot=str(path))


def main():
    """单线程运行冻结检查，独占本目录，不更新模型或正式训练。"""
    os.nice(10)
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "states").mkdir(exist_ok=True)
    cases = json.loads(SOURCE.read_text())["cases"]
    assert len(cases) == 122
    groups = {}
    for move in cases:
        groups.setdefault((move["episode"], move["slot"]), []).append(move)
    references = {(row["episode"], row["slot"]): row for row in json.loads(probe.SOURCE.read_text())}
    total = len(cases) * DRAWS * len(MODES)
    baseline = {name: subprocess.check_output(["git", "-c", "core.autocrlf=true", *command], cwd=ROOT, text=True)
                for name, command in (("branch", ["branch", "--show-current"]),
                                      ("head", ["rev-parse", "HEAD"]),
                                      ("dirty", ["status", "--short"]))}
    baseline.update(command=[sys.executable, "-B", *sys.argv], pid=os.getpid(), source=str(SOURCE),
                    checkpoint=str(ROOT / "output/runs/s3-hgnn-hgnn-mlp-gamma50_1127/seed10/checkpoints/checkpoint_0200.pt"),
                    started=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), draws=DRAWS, seed_prefix=20261202,
                    workers=1, threads=1, nice=os.nice(0), modes=list(MODES), candidates=len(cases), states=len(groups))
    probe.save_json(OUT / "baseline.json", baseline)
    completed, compute_s, evaluations = 0, 0.0, 0
    save_progress("initializing", started, completed, total, compute_s)
    probe.initialize_check()
    diag, ctx = probe.diag, probe.ctx
    rows = []
    # 先算候选较多的状态，使启动阶段的实测速度有足够比较次数。
    for (episode, slot), moves in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        snapshot, base, features, probabilities, evaluator, audit = prepare_state(references[episode, slot], moves, diag, ctx)
        results = [dict(dag=move["dag"], task=move["task"], source=move["source"], target=move["target"],
                        owner=move["owner"], probability=move["probability"],
                        gains_s={mode: [] for mode in MODES}) for move in moves]
        owners = sorted({move["owner"] for move in moves})
        backgrounds = []
        for draw in range(DRAWS):
            chunk_started = time.monotonic()
            seed = int(np.random.SeedSequence([20261202, episode, slot, draw, 1]).generate_state(1, dtype=np.uint64)[0])
            generator = torch.Generator().manual_seed(seed)
            choices = torch.multinomial(torch.from_numpy(probabilities), 1, generator=generator).numpy().ravel()
            sampled = {key: None if choice == 0 else int(choice - 1) for key, choice in zip(features.keys, choices)}
            assert all(node in snapshot.candidates[key[0]] for key, node in sampled.items())
            backgrounds.append(dict(draw=draw, seed=seed, assignment=[[list(key), node] for key, node in sampled.items()]))
            held = {}
            for owner in owners:
                background = dict(base)
                background.update({key: sampled[key] for key, manager in zip(features.keys, features.owners) if manager != owner})
                held[owner] = background, evaluator.score(background)
            for move, result in zip(moves, results):
                key = move["dag"], move["task"]
                fixed, score = held[move["owner"]]
                trial = dict(fixed)
                trial[key] = move["target"]
                result["gains_s"]["other_only"].append(float(score - evaluator.score(trial)))
                background = dict(sampled)
                background[key] = base[key]
                score = evaluator.score(background)
                trial = dict(background)
                trial[key] = move["target"]
                result["gains_s"]["all_others"].append(float(score - evaluator.score(trial)))
                completed += len(MODES)
            compute_s += time.monotonic() - chunk_started
            if (draw + 1) % 4 == 0:
                save_progress("running", started, completed, total, compute_s, episode=episode, slot=slot,
                              draws_completed=draw + 1, states_completed=len(rows),
                              evaluations=evaluations + evaluator.evaluations,
                              baseline_error=audit["baseline_error"], probability_error=audit["probability_error"],
                              sampled_candidates_legal=True)
        following = ctx["builder"].build(snapshot)
        assert features.keys == following.keys
        assert all(np.array_equal(getattr(features, key), getattr(following, key))
                   for key in ("observations", "task_features", "available_actions", "owners"))
        for result in results:
            result["summary"] = {mode: summarize_gains(result["gains_s"][mode], references[episode, slot]["dags"]) for mode in MODES}
            difference = np.array(result["gains_s"]["all_others"]) - result["gains_s"]["other_only"]
            result["paired_mode_difference"] = summarize_gains(difference, references[episode, slot]["dags"])
        row = dict(episode=episode, slot=slot, dags=references[episode, slot]["dags"], candidates=results,
                   backgrounds=backgrounds, audit=dict(**audit, inputs_equal=True, sampled_candidates_legal=True),
                   evaluations=evaluator.evaluations)
        probe.save_json(OUT / "states" / f"ep{episode}-slot{slot}.json", row)
        rows.append(row)
        evaluations += evaluator.evaluations
    flat = [move for row in rows for move in row["candidates"]]
    assert completed == total and len(flat) == 122
    summary = dict(source=str(SOURCE), candidates=len(flat), states=len(rows), draws=DRAWS,
                   modes={mode: dict(mean_positive=sum(move["summary"][mode]["mean_total_gain_s"] > 0 for move in flat),
                                     mean_negative=sum(move["summary"][mode]["mean_total_gain_s"] < 0 for move in flat),
                                     all_draws_positive=sum(move["summary"][mode]["positive_draws"] == DRAWS for move in flat),
                                     any_negative=sum(move["summary"][mode]["negative_draws"] > 0 for move in flat)) for mode in MODES},
                   positive_other_only_negative_all=sum(move["summary"]["other_only"]["mean_total_gain_s"] > 0
                                                       and move["summary"]["all_others"]["mean_total_gain_s"] < 0 for move in flat),
                   evaluations=evaluations, elapsed_s=time.monotonic() - started,
                   scope="固定旧HHM seed10 checkpoint200、从旧8背景预选的122候选。64套新背景独立于旧筛选；两模式共享他机动作，仅本机其他任务是否采样不同。每个收益是同背景只改一任务的全DAG总时延差，不能相加；有限样本均值不是已知真实期望，同状态的候选也非独立样本。不外推到checkpoint400、多训练种子、完整训练历史或Actor信息充分性。未训练、未改环境/奖励/网络/默认参数/正式接力。")
    probe.save_json(OUT / "summary.json", summary)
    save_progress("completed", started, completed, total, compute_s, states_completed=len(rows), evaluations=evaluations)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if OUT.exists():
            probe.save_json(OUT / "progress.json", dict(status="failed", pid=os.getpid(), error=repr(error)))
        raise
