"""核对静止用户跨回合布局、随机任务及默认移动场景回归。"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment_v2.settings import load_settings
from environment_v2.simulator import Simulator


def task_rows(snapshot):
    """保留可直接比较的到达和 DAG 原始内容。"""
    return [[d.id, d.ue_id, [list(edge) for edge in d.edges], d.cpu_cycles.tolist(), d.input_bits.tolist(),
             d.output_bits.tolist(), d.levels.tolist()] for d in snapshot.new_dags]


def run_episode(settings, seed, episode, stationary=False):
    """记录完整回合外生数据并核对实际位置不动。"""
    simulator = Simulator(settings)
    snapshot = simulator.reset(seed, episode)
    initial = snapshot.ue_positions.copy()
    rows = []
    while snapshot is not None:
        rows.append(dict(slot=snapshot.slot, users=snapshot.ue_positions.tolist(),
                         uavs=snapshot.uav_positions.tolist(), tasks=task_rows(snapshot)))
        if stationary:
            assert np.array_equal(snapshot.ue_positions, initial)
            assert np.all(simulator.ue.speeds == 0)
        placements = [((dag.id, node), None) for dag in snapshot.new_dags
                      if dag.id in snapshot.candidates for node in range(dag.num_tasks)]
        result, snapshot = simulator.step(np.zeros((settings.uav.count, 2)), placements)
        assert result.invalid_placements == 0
    if stationary:
        assert np.array_equal(simulator.ue.positions, initial)
    return rows


def main():
    """保存修改前记录或核对修改后默认和静止场景。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record-default', action='store_true')
    options = parser.parse_args()
    output = ROOT / 'output/checks/stationary'
    output.mkdir(parents=True, exist_ok=True)
    settings = load_settings(ROOT / 'config')
    path = output / 'default.json'
    default = run_episode(settings, 10, 3)
    if options.record_default:
        path.write_text(json.dumps(default), encoding='utf-8')
        print('DEFAULT_RECORDED')
        return
    assert default == json.loads(path.read_text(encoding='utf-8'))
    fixed = settings._replace(user=replace(settings.user, stationary=True))
    layouts, task_counts = {}, {}
    for seed in (1, 10, 11, 12):
        first, second = Simulator(fixed), Simulator(fixed)
        a, b = first.reset(seed, 0), second.reset(seed, 79)
        assert np.array_equal(a.ue_positions, b.ue_positions)
        assert not np.array_equal(a.uav_positions, b.uav_positions)
        assert not np.array_equal(first.region.centers, second.region.centers)
        assert task_rows(a) != task_rows(b)
        layouts[seed] = a.ue_positions.tolist()
    assert all(layouts[1] != layouts[seed] for seed in (10, 11, 12))
    for episode in (0, 1):
        rows = run_episode(fixed, 10, episode, stationary=True)
        task_counts[episode] = [len(row['tasks']) for row in rows]
        assert rows == run_episode(fixed, 10, episode, stationary=True)
    assert task_counts[0] != task_counts[1]
    report = dict(default_regression=True, fixed_across_slots=True,
                  fixed_across_episodes_and_instances=True, evaluation_layout_distinct=True,
                  arrivals_and_dags_random=True, same_episode_reproducible=True,
                  hotspots_and_uavs_resampled=True, layouts=layouts, task_counts=task_counts)
    (output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('STATIONARY_PASS')


if __name__ == '__main__':
    main()
