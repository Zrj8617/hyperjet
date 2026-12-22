"""复核已保存卸载机会的收益量级及固定本机背景的限制。"""

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import pickle
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "output/checks/placement_context_1202/states.json"
REFERENCE = ROOT / "output/checks/placement_probe_1201/frozen.json"
OUT = ROOT / "output/checks/placement_residual_1202"


def save_json(path, value):
    """保存原始分析结果及来源。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def summarize_values(values):
    """统计分位数，不累加不同迁移的收益。"""
    fractions = [0, .25, .5, .75, .9, 1]
    return dict(zip((str(q) for q in fractions), np.quantile(values, fractions).tolist()))


def main():
    """只读旧JSON和冻结快照，不调用策略、环境或随机采样。"""
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = {name: subprocess.check_output(["git", "-c", "core.autocrlf=true", *command], cwd=ROOT, text=True)
                for name, command in (("branch", ["branch", "--show-current"]),
                                      ("head", ["rev-parse", "HEAD"]),
                                      ("dirty", ["status", "--short"]))}
    baseline.update(command=[sys.executable, "-B", *sys.argv], source=str(SOURCE), reference=str(REFERENCE),
                    started=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), threads=1)
    save_json(OUT / "baseline.json", baseline)
    states = json.loads(SOURCE.read_text())
    references = {(row["episode"], row["slot"]): row for row in json.loads(REFERENCE.read_text())}
    cases, contexts, audits = [], [], []
    for episode in sorted({row["episode"] for row in states}):
        selected = [row for row in states if row["episode"] == episode]
        with Path(selected[0]["snapshot"]).open("rb") as stream:
            frozen = pickle.load(stream)
        for state in selected:
            reference = references[episode, state["slot"]]
            item = next(row for row in frozen["samples"] if row["slot"] == state["slot"])
            snapshot, assignment = item["snapshot"], item["hh"]
            owners = {dag.id: int(snapshot.manager_uav[dag.ue_id]) for dag in snapshot.new_dags}
            assert len(snapshot.new_dags) == reference["dags"]
            alternatives = defaultdict(list)
            for move in reference["single"]:
                alternatives[move["dag"], move["task"]].append(move)
            # 原检查只保存改选动作的概率，所选动作概率由其余合法概率补足。
            chosen = {key: 1 - sum(move["probability"] for move in moves)
                      for key, moves in alternatives.items()}
            assert set(chosen) == set(assignment) and len(chosen) == reference["tasks"]
            assert all(0 < probability <= 1 and probability + 1e-6 >= max(move["probability"] for move in alternatives[key])
                       for key, probability in chosen.items())
            kept = [move for move in state["moves"] if move["probability"] < .01 and min(move["gains_s"]) > 0]
            for owner in sorted({move["owner"] for move in kept}):
                backgrounds = [row for row in state["backgrounds"] if row["owner"] == owner]
                unique = {tuple((tuple(key), node) for key, node in row["assignment"]) for row in backgrounds}
                contexts.append(dict(episode=episode, slot=state["slot"], owner=owner, draws=len(backgrounds),
                                     unique_backgrounds=len(unique), changed_tasks=[row["changed_tasks"] for row in backgrounds]))
            for move in kept:
                key = move["dag"], move["task"]
                assert assignment[key] == move["source"] and owners[key[0]] == move["owner"]
                others = [other for other in chosen if owners[other[0]] == move["owner"] and other != key]
                probabilities = np.array([chosen[other] for other in others])
                gains = np.array(move["gains_s"])
                cases.append(dict(**move, episode=episode, slot=state["slot"], dags=reference["dags"],
                                  mean_dag_gain_s=float(gains.mean() / reference["dags"]),
                                  min_dag_gain_s=float(gains.min() / reference["dags"]),
                                  other_local_tasks=len(others), expected_other_changes=float((1 - probabilities).sum()),
                                  all_other_local_base_probability=float(np.exp(np.log(probabilities).sum()))))
            audits.append(dict(episode=episode, slot=state["slot"], probability_tasks=len(chosen),
                               minimum_chosen_probability=min(chosen.values())))
    assert len(cases) == 122
    unique_tasks = {(row["episode"], row["slot"], row["dag"], row["task"]) for row in cases}
    unique_dags = {(row["episode"], row["slot"], row["dag"]) for row in cases}
    state_counts = Counter((row["episode"], row["slot"]) for row in cases)
    source_counts = Counter("ue" if row["source"] is None else "manager" if row["source"] == row["owner"] else "neighbor"
                            for row in cases)
    summary = dict(source=str(SOURCE), reference=str(REFERENCE), states_reviewed=len(states), trials=len(cases),
                   unique_tasks=len(unique_tasks), unique_dags=len(unique_dags), states_with_cases=len(state_counts),
                   episodes_with_cases=len({row["episode"] for row in cases}), source_counts=dict(source_counts),
                   state_counts=[dict(episode=key[0], slot=key[1], trials=count) for key, count in sorted(state_counts.items())],
                   probability=summarize_values([row["probability"] for row in cases]),
                   total_delay_gain_s=summarize_values([row["mean_gain_s"] for row in cases]),
                   mean_dag_gain_s=summarize_values([row["mean_dag_gain_s"] for row in cases]),
                   minimum_mean_dag_gain_s=summarize_values([row["min_dag_gain_s"] for row in cases]),
                   cases_mean_dag_gain_at_least_10ms=sum(row["mean_dag_gain_s"] >= .01 for row in cases),
                   other_local_tasks=summarize_values([row["other_local_tasks"] for row in cases]),
                   expected_other_changes=summarize_values([row["expected_other_changes"] for row in cases]),
                   all_other_local_base_probability=summarize_values([row["all_other_local_base_probability"] for row in cases]),
                   cases_all_other_local_base_probability_below_1pct=sum(row["all_other_local_base_probability"] < .01 for row in cases),
                   owner_contexts=len(contexts), unique_background_counts=dict(Counter(str(row["unique_backgrounds"]) for row in contexts)),
                   examples=sorted(cases, key=lambda row: row["mean_dag_gain_s"], reverse=True)[:5],
                   scope="只分析原20状态中筛出的122个任务—候选尝试；仍为原8背景，非独立复验。收益按每状态全部DAG数折算仅便于解释，不改训练奖励口径；各迁移收益不能相加。所选动作概率由保存的全部合法改选概率补足，再按既定独立采样规则计算本机其他动作全等于原确定性分配的概率；它只是背景限制的量化，不能凭某个联合分配概率低就判定原检查无效，也未证明完整随机背景下收益必反转。未调用策略、EventRuntime、采样、训练、GPU或接力。",
                   finished=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
    save_json(OUT / "cases.json", dict(cases=cases, owner_contexts=contexts, probability_audit=audits))
    save_json(OUT / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "examples"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
