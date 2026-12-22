"""无模型的持久环境 worker，负责特征、建图和物理步进。"""

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import sys
import traceback
from dataclasses import asdict
from time import perf_counter
import numpy as np

from environment_v2.simulator import Simulator
from methods_v2.ers import ERS
from methods_v2.mappo.features import FeatureBuilder
from methods_v2.mappo.reward import compute_reward_terms
from methods_v2.baselines.policies import choose_heft, choose_heft_uav, follow_users
from experiments_v2.runs.metrics import EpisodeMetrics


def graph_needs(args):
    """按真正使用的学习分支判定图需求。"""
    flight = args.flight == "actor" and args.flight_encoder == "hgnn"
    placement = args.placement == "actor" and args.placement_actor == "hgnn"
    return flight, placement, args.critic == "hgnn"


class Environment:
    """保留一个回合的环境、特征和图快照，不导入学习模块。"""

    def __init__(self, settings, args):
        """仅在需要图时载入构图与划分。"""
        self.settings, self.args = settings, args
        self.env = Simulator(settings)
        self.ers = ERS(self.env.router, settings)
        self.builder = FeatureBuilder(settings, self.ers, args.user_info)
        self.needs = graph_needs(args)
        self.graph_builder = None
        if any(self.needs):
            from methods_v2.hypergraph.graph import GraphBuilder
            self.graph_builder = GraphBuilder(settings, self.ers, args.hypergraph)

    def reset(self, seed, episode, actions=()):
        """重置本局，续训时按原动作重建环境和回合统计。"""
        self.seed, self.episode = seed, episode
        self.flight_rng = np.random.default_rng(np.random.SeedSequence([seed, episode, 101]))
        self.snapshot = self.env.reset(seed, episode)
        self.metrics = EpisodeMetrics(self.settings.scheduling)
        if actions:
            for action in actions:
                result = self.step(action)
            return result["frame"]
        return self.build_frame()

    def build_frame(self):
        """每帧构造一次特征，飞行与卸载复用已划分的局部图。"""
        features = self.builder.build(self.snapshot)
        frame = dict(features=features, inputs={})
        if getattr(self.args, "record_weights", False):
            from types import SimpleNamespace
            frame["geometry"] = SimpleNamespace(**{
                key: getattr(self.snapshot, key)
                for key in ("manager_uav", "coverage", "ue_positions", "uav_positions")
            })
        if getattr(self.args, "record_inputs", False):
            ue = self.env.ue
            frame["external"] = dict(centers=self.env.region.centers.copy(), ue=ue.positions.copy(),
                                     speeds=ue.speeds.copy(), headings=ue.headings.copy(),
                                     initial=self.env.uav.positions.copy() if self.snapshot.slot == 0 else None,
                                     dags=self.snapshot.new_dags,
                                     streams={k: v.bit_generator.state for k, v in vars(self.env.streams).items()})
        flight, placement, critic = self.needs
        if not any(self.needs):
            return frame
        from methods_v2.hypergraph.partition import partition_graph
        def partition(graph):
            return partition_graph(graph, self.args.hypergraph["hyperedges"]["partition"])[0]
        builder, inputs = self.graph_builder, frame["inputs"]
        locals_ = {}
        if flight:
            locals_ = {i: partition(builder.build_local(self.snapshot, i, features))
                       for i in range(self.settings.uav.count)}
            inputs.update(flight_graphs=list(locals_.values()),
                          flight_nodes=[g.uav_indices[i] for i,g in locals_.items()])
        if placement:
            graphs, indices, candidates = [], [], []
            order = {key:i for i,key in enumerate(features.keys)}
            dags = {dag.id:dag for dag in self.snapshot.new_dags}
            for owner in np.unique(features.owners):
                graph = locals_.get(owner)
                if graph is None:
                    graph = partition(builder.build_local(self.snapshot, int(owner), features))
                graphs.append(graph)
                indices.append(np.array([order[key] for key in graph.task_keys], dtype=np.int64))
                nodes = np.full((len(graph.task_keys), self.settings.uav.count+1), -1, dtype=np.int64)
                for row,(dag_id,_) in enumerate(graph.task_keys):
                    nodes[row,0] = graph.ue_indices[dags[dag_id].ue_id]
                    for uav,index in graph.uav_indices.items(): nodes[row,uav+1] = index
                candidates.append(nodes)
            inputs["graph_inputs"] = dict(local_graphs=graphs, slot_task_indices=indices,
                                           candidate_nodes=candidates)
        if critic:
            graph = partition(builder.build_global(self.snapshot, features))
            scales = builder.scales
            dags = self.snapshot.new_dags
            inputs.update(global_graph=graph, global_stats=np.array((
                len(dags)/scales.dags, (len(dags)-len(self.snapshot.candidates))/scales.dags,
                len(graph.task_keys)/scales.tasks,
                sum(d.cpu_cycles.sum() for d in dags)/scales.global_cycles,
                features.state[-1],
            ),dtype=np.float32))
        return frame

    def step(self, action):
        """执行学习动作或既有规则动作，终止帧不连接reset状态。"""
        if self.args.flight == "actor" and self.args.placement == "actor":
            flight, placements = action
        elif self.args.flight == "follow":
            flight = follow_users(self.snapshot, self.settings, self.flight_rng)
            placements = action
        else:
            flight = action
            placements = {"heft":choose_heft,"heft_uav":choose_heft_uav}[self.args.placement](self.snapshot,self.ers)
        result, following = self.env.step(flight, placements)
        terms = compute_reward_terms(
            result, self.settings.scheduling.deadline_s, self.args.expected_arrivals,
            snapshot=self.snapshot, reward_mode=self.args.reward_mode, delay_count=self.args.delay_count,
            flight_energy_ref=self.args.flight_energy_ref,
        )
        reward = terms.total
        slot = self.snapshot.slot
        settlements = self.metrics.add(self.snapshot, result, placements, capture=True)
        self.metrics.reward += reward
        self.snapshot = following
        step = dict(
            slot=slot, done=result.done, reward=reward, reward_mode=self.args.reward_mode,
            arrival_open=slot < self.settings.scheduling.arrival_slots,
            arrivals=len(result.offers), completed=len(result.completed_dags),
            timed_out=len(result.timed_out_dags), finished_tasks=result.finished_tasks,
            active_dags=result.active_dags, invalid_placements=result.invalid_placements,
            offers=[asdict(offer) for offer in result.offers], settlements=settlements,
            delay_penalty=-terms.delay_reward, energy_penalty=-terms.energy_reward,
            **asdict(terms),
        )
        if self.args.reward_mode == "v1":
            step["landing"] = self.env.uav.positions[:, :2].tolist()
        return dict(reward=reward,done=result.done,slot=slot,
                    step=step,
                    frame=self.build_frame() if following is not None else None,
                    metrics=self.metrics.report() if result.done else None,
                    invalid=result.invalid_placements, totals=self.metrics if result.done else None)


def serve(connection, settings, args):
    """在固定 Pipe 上接收reset/step，异常透传到父进程。"""
    try:
        environment = Environment(settings,args)
        evaluation = None
        connection.send(dict(pid=os.getpid(),torch_loaded="torch" in sys.modules,
                             threads={k:os.environ[k] for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS")}))
        while True:
            command, payload = connection.recv()
            if command == "close": break
            start = perf_counter()
            if command.startswith("eval_"):
                if evaluation is None: evaluation = Environment(settings,args)
                value = evaluation.reset(*payload) if command == "eval_reset" else evaluation.step(payload)
            else:
                value = environment.reset(*payload) if command == "reset" else environment.step(payload)
            connection.send(dict(value=value,worker_s=perf_counter()-start))
    except EOFError:
        pass
    except BaseException:
        connection.send(dict(error=traceback.format_exc()))
    finally:
        connection.close()
