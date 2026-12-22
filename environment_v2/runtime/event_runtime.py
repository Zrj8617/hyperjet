"""按事件推进跨时隙的单核计算、逐跳传输与 DAG 截止。"""

from collections import defaultdict, deque
from dataclasses import dataclass
import heapq
from itertools import count

import numpy as np
from numpy.typing import NDArray

from ..communication.channel_model import LinkType
from ..communication.routing import Hop, Router
from ..contracts import DataView, Placements, TaskView
from ..settings import Settings
from ..types import DAGStatus, TaskKey, TaskStatus, TransferStatus
from ..workload.dag_generator import DAG
from .channel_queue import DirectedChannelState, TransferJob, TransferRecord
from .communication_resources import allocate_transfers
from .dag_runtime import DAGRuntime
from .server_queue import ServerState
from .task_runtime import TaskRuntime


@dataclass
class _TransferBinding:
    """记录实际物理跳和创建它的数据请求，共用时不绑定单个消费者。"""

    record: TransferRecord
    job: TransferJob


class EventRuntime:
    """在一整个回合中保留队列、活动 DAG 和事件。"""

    def __init__(
        self, settings: Settings, router: Router,
        ue_positions: NDArray[np.float64], uav_positions: NDArray[np.float64],
        start_s: float = 0.0,
    ):
        """建立回合执行状态，初始队列为空。"""
        self.settings = settings
        self.router = router
        self.channel_model = router.channel
        self.ue_positions = ue_positions
        self.uav_positions = uav_positions
        self.now = start_s
        self.servers = {
            ("uav", index): ServerState(settings.uav.cpu_frequency_hz, settings.uav.kappa)
            for index in range(len(uav_positions))
        }
        self.servers.update({
            ("ue", index): ServerState(settings.user.cpu_frequency_hz, 0.0)
            for index in range(len(ue_positions))
        })
        self.channels: dict[Hop, DirectedChannelState] = {}
        self.tasks: dict[TaskKey, TaskRuntime] = {}
        self.dag_runtimes: dict[int, DAGRuntime] = {}
        self._channel_gains: dict[Hop, float] = {}
        self._reachable: dict[Hop, bool] = {}
        self._active_transfers: dict[Hop, TransferJob] = {}
        self._bindings: dict[int, _TransferBinding] = {}
        self._waiting_routes: list[TransferRecord] = []
        self._ready_for_server: list[TaskKey] = []
        self._events: list[tuple[float, int, str, object]] = []
        self._event_counter = count()
        self._transfer_counter = count()
        self._communication_changed = False
        self._at_boundary = False

    def admit(self, dags: list[tuple[DAG, int]], placements: Placements) -> dict[int, DAGRuntime]:
        """仅新到达建立运行记录，随后按整轮分配处理新旧节点。"""
        assignments = dict(placements)
        admitted = {}
        for dag, access_uav in dags:
            runtime = DAGRuntime(dag, access_uav)
            admitted[dag.id] = self.dag_runtimes[dag.id] = runtime
            self._schedule(dag.deadline_time_s, "deadline", dag.id)
            predecessors = {node: set() for node in range(dag.num_tasks)}
            for parent, child in dag.edges:
                predecessors[child].add((dag.id, parent))
            for node in range(dag.num_tasks):
                key = (dag.id, node)
                task = TaskRuntime(
                    key, assignments[key], dag.cpu_cycles[node], dag.input_bits[node],
                    predecessors[node],
                )
                runtime.tasks[node] = self.tasks[key] = task
                if not task.predecessors:
                    runtime.holders["input", node] = {None: self.now}

        # 先更新本轮所有设备，再补传和撤销，避免互换目标时丢失已有进度。
        changed = []
        affected = set()
        for key, destination in placements:
            task = self.tasks[key]
            if key[0] not in admitted:
                if destination == task.execution_node:
                    continue
                affected.add(key[0])
                if task.status == TaskStatus.QUEUED_COMPUTE:
                    self.servers[self._server_key(task)].queued.remove(task)
                    task.past_queues.append((task.execution_node, task.ready_time_s, self.now))
                task.execution_node = destination
                task.status = TaskStatus.WAITING_DATA
                task.input_arrival_s = task.ready_time_s = task.input_record = None
                task.predecessor_arrival_s.clear()
                task.predecessor_records.clear()
            changed.append(task)
        for task in changed:
            runtime = self.dag_runtimes[task.key[0]]
            if not task.predecessors:
                self._request(runtime, "input", task.key[1], task.execution_node)
            for parent in sorted(task.predecessors):
                if self.tasks[parent].status == TaskStatus.FINISHED:
                    self._request(runtime, "predecessor", parent[1], task.execution_node)
        for dag_id in affected:
            runtime = self.dag_runtimes[dag_id]
            unused = [record for record in runtime.requests.values()
                      if record.purpose != "return" and not self._consumers(runtime, record)]
            self._withdraw(runtime, unused)
        return admitted

    def cancel_invalid(self, invalid_dags: set[int]) -> list[DAGRuntime]:
        """在步首释放非法分配所属的活动 DAG，单独交给接口结算。"""
        self.expired = []
        self._cancel(invalid_dags)
        return self.expired

    def get_progress(self):
        """只给出静态 DAG、任务进度和数据位置，不暴露队列或在传作业。"""
        tasks, data = {}, {}
        for dag_id, runtime in self.dag_runtimes.items():
            for task in runtime.tasks.values():
                remaining = 0.
                cycles = 0. if task.status == TaskStatus.FINISHED else task.cpu_cycles
                if task.status == TaskStatus.RUNNING:
                    remaining = self.servers[self._server_key(task)].running.finish_time_s - self.now
                    cycles = remaining * self.servers[self._server_key(task)].frequency_hz
                tasks[task.key] = TaskView(task.execution_node, task.status, remaining, float(cycles))
            for key, holders in runtime.holders.items():
                data[dag_id, *key] = DataView(tuple(holders), {})
            for record in runtime.requests.values():
                paths = data[dag_id, *record.data].paths
                paths[record.target] = tuple((job.hop, job.remaining_bits) for job in record.jobs
                                             if job.status not in (TransferStatus.FINISHED, TransferStatus.CANCELLED))
        return tuple(r.dag for r in self.dag_runtimes.values()), tasks, data

    def advance(self, end_s: float) -> None:
        """推进到步末，记录这一步的结算、完成数和服务能耗。"""
        self.completed: list[DAGRuntime] = []
        self.expired: list[DAGRuntime] = []
        self.finished_tasks = 0
        self.compute_energy_j = self.tx_energy_j = self.return_energy_j = self.ue_tx_energy_j = 0.0
        self._dispatch()
        while self._events and self._events[0][0] <= end_s:
            timestamp = self._events[0][0]
            self._advance_clock(timestamp)
            self._at_boundary = timestamp == end_s
            deadlines = []
            while self._events and self._events[0][0] == timestamp:
                _, _, kind, payload = heapq.heappop(self._events)
                if kind == "transfer_finish":
                    self._handle_transfer_finish(payload)
                elif kind == "compute_finish":
                    self._handle_compute_finish(payload)
                else:
                    deadlines.append(payload)
            self._cancel(deadlines)
            if self._at_boundary:
                break
            self._dispatch()
        self._advance_clock(end_s)
        self._enqueue_ready()
        self._at_boundary = True

    def refresh_positions(
        self, ue_positions: NDArray[np.float64], uav_positions: NDArray[np.float64],
    ) -> None:
        """更新步末位置，暂停断链并让旧数据先选路入队。"""
        self.ue_positions = ue_positions
        self.uav_positions = uav_positions
        self._at_boundary = False
        self._channel_gains.clear()
        self._reachable.clear()
        for hop, job in list(self._active_transfers.items()):
            if self._can_send(hop):
                job.channel_gain = self._channel_gain(hop)
            else:
                self._stop_transfer(job, TransferStatus.PAUSED)
        self._communication_changed = True
        for runtime in self.dag_runtimes.values():
            runtime.access_uav = self.router.nearest_uav(ue_positions[runtime.dag.ue_id], uav_positions)
        self._waiting_routes = [
            data for data in self._waiting_routes if not self._route_data(data)
        ]

    def get_backlogs(self) -> tuple[NDArray[np.float64], ...]:
        """返回 UE/UAV 的 CPU 积压秒数及当前发送端的待传比特。"""
        bits = defaultdict(float)
        for hop, channel in self.channels.items():
            bits[hop.sender_key] += sum(job.remaining_bits for job in channel.queued)
            if channel.active is not None:
                bits[hop.sender_key] += channel.active.remaining_bits
        for data in self._waiting_routes:
            dag = self.dag_runtimes[data.dag_id].dag
            sender = ("ue", dag.ue_id) if data.source is None else ("uav", data.source)
            bits[sender] += data.bits
        return (
            np.array([self.servers["ue", i].backlog_s(self.now) for i in range(len(self.ue_positions))]),
            np.array([self.servers["uav", i].backlog_s(self.now) for i in range(len(self.uav_positions))]),
            np.array([bits["ue", i] for i in range(len(self.ue_positions))]),
            np.array([bits["uav", i] for i in range(len(self.uav_positions))]),
        )

    def _schedule(self, at: float, kind: str, payload: object) -> None:
        heapq.heappush(self._events, (at, next(self._event_counter), kind, payload))

    def _server_key(self, task: TaskRuntime) -> tuple[str, int]:
        if task.execution_node is None:
            return ("ue", self.dag_runtimes[task.key[0]].dag.ue_id)
        return ("uav", task.execution_node)

    def _can_send(self, hop: Hop) -> bool:
        if hop not in self._reachable:
            self._reachable[hop] = self.router.is_reachable(hop, self.ue_positions, self.uav_positions)
        return self._reachable[hop]

    def _channel_gain(self, hop: Hop) -> float:
        if hop not in self._channel_gains:
            tx = (self.ue_positions if hop.link_type == LinkType.GROUND_TO_AIR
                  else self.uav_positions)
            rx = (self.ue_positions if hop.link_type == LinkType.AIR_TO_GROUND
                  else self.uav_positions)
            self._channel_gains[hop] = self.channel_model.average_channel_gain(
                tx[hop.sender], rx[hop.receiver], hop.link_type,
            )
        return self._channel_gains[hop]

    def _consumers(self, runtime, record):
        nodes = ((record.node,) if record.purpose == "input" else runtime.successors[record.node])
        return [runtime.tasks[i] for i in nodes
                if runtime.tasks[i].execution_node == record.target
                and runtime.tasks[i].status == TaskStatus.WAITING_DATA]

    def _request(self, runtime, purpose, node, target):
        dag = runtime.dag
        key = (purpose, node, target)
        record = runtime.requests.get(key)
        holders = runtime.holders[purpose, node]
        if record is None:
            bits = dag.input_bits[node] if purpose == "input" else dag.output_bits[node]
            record = TransferRecord(dag.id, purpose, node, next(iter(holders)), target, bits)
            runtime.transfers.append(record)
            if target in holders:
                self._deliver(runtime, record)
                return
            runtime.requests[key] = record
            if self._at_boundary or not self._route_data(record):
                self._waiting_routes.append(record)
        if purpose == "return":
            runtime.tasks[node].return_record = record
        else:
            for task in self._consumers(runtime, record):
                if purpose == "input":
                    task.input_record = record
                else:
                    task.predecessor_records[dag.id, node] = record

    def _route_data(self, record: TransferRecord) -> bool:
        runtime = self.dag_runtimes[record.dag_id]
        holders = runtime.holders[record.data]
        route = self.router.select_source(holders, record.target, runtime.dag.ue_id, record.bits,
                                          self.ue_positions, self.uav_positions, runtime.access_uav)
        if route is None:
            return False
        # 选好当前路径后，只复用同一数据、同一有向跳上的进度。
        shared = {job.hop: job for other in runtime.requests.values() if other.data == record.data
                  for job in other.jobs if job.status not in (TransferStatus.FINISHED, TransferStatus.CANCELLED)}
        jobs = []
        for hop in route.hops:
            job = shared.get(hop)
            if job is None:
                job = TransferJob(next(self._transfer_counter), hop, record.bits, self._channel_gain(hop))
                self._bindings[job.transfer_id] = _TransferBinding(record, job)
            jobs.append(job)
        record.jobs = tuple(jobs)
        first = jobs[0]
        record.source = None if first.hop.link_type == LinkType.GROUND_TO_AIR else first.hop.sender
        if first.source_ready_s is None:
            self._enqueue_transfer(first)
        return True

    def _enqueue_transfer(self, job: TransferJob) -> None:
        job.source_ready_s = self.now
        if job.hop not in self.channels:
            self.channels[job.hop] = DirectedChannelState()
        self.channels[job.hop].enqueue(job)

    def _deliver(self, runtime, record):
        record.finish_time_s = self.now
        if record.purpose == "return":
            self._finish_sink(record.dag_id)
            return
        for task in self._consumers(runtime, record):
            if record.purpose == "input":
                task.input_record = record
                task.input_arrival_s = self.now
            else:
                parent = (record.dag_id, record.node)
                if parent in task.predecessor_arrival_s:
                    continue
                task.predecessor_records[parent] = record
                task.predecessor_arrival_s[parent] = self.now
                if len(task.predecessor_arrival_s) < len(task.predecessors):
                    continue
            task.ready_time_s = self.now
            task.status = TaskStatus.QUEUED_COMPUTE
            self._ready_for_server.append(task.key)

    def _withdraw(self, runtime, records):
        if not records:
            return
        for record in records:
            del runtime.requests[*record.data, record.target]
            record.cancelled_s = self.now
        self._waiting_routes = [r for r in self._waiting_routes if r.cancelled_s is None]
        retained = {j.transfer_id for r in runtime.requests.values() for j in r.jobs}
        self._cancel_hops(j for r in records for j in r.jobs if j.transfer_id not in retained)

    def _cancel_hops(self, jobs):
        for job in jobs:
            if job.status in (TransferStatus.FINISHED, TransferStatus.CANCELLED):
                continue
            job.cancelled_s = self.now
            if job.source_ready_s is not None:
                channel = self.channels[job.hop]
                if channel.active is job:
                    channel.finish_active()
                    self._stop_transfer(job, TransferStatus.CANCELLED)
                else:
                    channel.queued.remove(job)
                if channel.active is None and not channel.queued:
                    del self.channels[job.hop]
            job.status = TransferStatus.CANCELLED
        self._events = [event for event in self._events
                        if event[2] != "transfer_finish" or self._bindings[event[3]].job.cancelled_s is None]
        heapq.heapify(self._events)

    def _advance_clock(self, at: float) -> None:
        elapsed = at - self.now
        if elapsed:
            for server in self.servers.values():
                if server.running is not None and server.kappa:
                    energy = server.kappa * server.frequency_hz**3 * elapsed
                    self.tasks[server.running.task_key].compute_energy_j += energy
                    self.compute_energy_j += energy
            for job in self._active_transfers.values():
                job.remaining_bits = max(0.0, job.remaining_bits - job.rate_bps * elapsed)
                energy = job.power_w * elapsed
                job.tx_energy_j += energy
                job.sending_s += elapsed
                if job.hop.sender_key[0] == "ue":
                    self.ue_tx_energy_j += energy
                elif self._bindings[job.transfer_id].record.purpose == "return":
                    self.return_energy_j += energy
                else:
                    self.tx_energy_j += energy
        self.now = at

    def _stop_transfer(self, job: TransferJob, status: TransferStatus) -> None:
        if self._active_transfers.pop(job.hop, None) is not None:
            self._communication_changed = True
        job.status = status
        job.bandwidth_hz = job.power_w = job.rate_bps = 0.0
        job.predicted_finish_s = None

    def _handle_transfer_finish(self, transfer_id: int) -> None:
        binding = self._bindings[transfer_id]
        record, job = binding.record, binding.job
        channel = self.channels[job.hop]
        channel.finish_active()
        if not channel.queued:
            del self.channels[job.hop]
        self._stop_transfer(job, TransferStatus.FINISHED)
        job.finish_time_s = self.now
        job.remaining_bits = 0.0
        runtime = self.dag_runtimes[record.dag_id]
        receiver = self.router.receiver(job.hop)
        runtime.holders[record.data][receiver] = self.now
        for request in list(runtime.requests.values()):
            if request.data != record.data:
                continue
            if request.target == receiver:
                if request.jobs and request.jobs[-1] is job:
                    del runtime.requests[*request.data, receiver]
                    self._deliver(runtime, request)
                else:
                    # 新路径先送达旧目标，撤销旧路后直接使用本机数据。
                    self._withdraw(runtime, [request])
                    self._request(runtime, *request.data, receiver)
            elif len(request.jobs) == 2:
                first, following = request.jobs
                if self.router.receiver(first.hop) == receiver:
                    # 中继从另一条路径收齐时，原首跳已无用，后续跳仍可发送。
                    if first is not job:
                        self._cancel_hops([first])
                    if following.source_ready_s is None:
                        self._enqueue_transfer(following)

    def _handle_compute_finish(self, server_key: tuple[str, int]) -> None:
        record = self.servers[server_key].finish()
        task = self.tasks[record.task_key]
        task.status = TaskStatus.FINISHED
        task.finish_time_s = self.now
        self.finished_tasks += 1
        runtime = self.dag_runtimes[task.key[0]]
        node = task.key[1]
        if runtime.successors[node]:
            runtime.holders["predecessor", node] = {task.execution_node: self.now}
            targets = dict.fromkeys(runtime.tasks[i].execution_node for i in runtime.successors[node])
            for destination in targets:
                self._request(runtime, "predecessor", node, destination)
        elif self.settings.scheduling.result_return and task.execution_node is not None:
            runtime.holders["return", node] = {task.execution_node: self.now}
            self._request(runtime, "return", node, None)
        else:
            self._finish_sink(runtime.dag.id)

    def _finish_sink(self, dag_id: int) -> None:
        runtime = self.dag_runtimes[dag_id]
        runtime.remaining_sinks -= 1
        if runtime.remaining_sinks == 0:
            runtime.finish_time_s = runtime.settled_time_s = self.now
            runtime.status = DAGStatus.COMPLETED
            self.completed.append(runtime)
            self._retire(runtime)

    def _cancel(self, deadlines: list[int]) -> None:
        expired = [self.dag_runtimes[dag_id] for dag_id in deadlines if dag_id in self.dag_runtimes]
        if not expired:
            return
        dag_ids = {runtime.dag.id for runtime in expired}
        for runtime in expired:
            self._withdraw(runtime, list(runtime.requests.values()))
        released = set()
        for key, server in self.servers.items():
            if server.running is not None and server.running.task_key[0] in dag_ids:
                server.finish()
                released.add(key)
            server.queued = deque(task for task in server.queued if task.key[0] not in dag_ids)
        self._ready_for_server = [key for key in self._ready_for_server if key[0] not in dag_ids]
        self._events = [
            event for event in self._events
            if not ((event[2] == "compute_finish" and event[3] in released)
                    or (event[2] == "deadline" and event[3] in dag_ids))
        ]
        heapq.heapify(self._events)
        for runtime in expired:
            for task in runtime.tasks.values():
                if task.status != TaskStatus.FINISHED:
                    task.status = TaskStatus.CANCELLED
            runtime.status = DAGStatus.TIMED_OUT
            runtime.settled_time_s = self.now
            self.expired.append(runtime)
            self._retire(runtime)

    def _retire(self, runtime: DAGRuntime) -> None:
        del self.dag_runtimes[runtime.dag.id]
        for task in runtime.tasks.values():
            del self.tasks[task.key]
        for _, job in runtime.iter_hops():
            del self._bindings[job.transfer_id]

    def _enqueue_ready(self) -> None:
        # 同刻到齐的任务沿用 DAG 和子任务编号的顺序。
        for key in sorted(self._ready_for_server):
            task = self.tasks[key]
            self.servers[self._server_key(task)].enqueue(task)
        self._ready_for_server.clear()

    def _dispatch(self) -> None:
        self._enqueue_ready()
        for hop in sorted(self.channels, key=lambda hop: (hop.link_type.value, hop.sender, hop.receiver)):
            if hop in self._active_transfers or not self._can_send(hop):
                continue
            channel = self.channels[hop]
            job = channel.active or channel.start_head()
            job.status = TransferStatus.ACTIVE
            job.channel_gain = self._channel_gain(hop)
            if job.start_time_s is None:
                job.start_time_s = self.now
            self._active_transfers[hop] = job
            self._communication_changed = True
        if self._communication_changed:
            self._reallocate_transfers()
        for server_key, server in self.servers.items():
            record = server.dispatch(self.now)
            if record is None:
                continue
            task = self.tasks[record.task_key]
            task.status = TaskStatus.RUNNING
            task.start_time_s = self.now
            self._schedule(record.finish_time_s, "compute_finish", server_key)

    def _reallocate_transfers(self) -> None:
        allocate_transfers(
            self._active_transfers, self.channel_model,
            self.settings.user.transmit_power_w, self.settings.uav.transmit_power_w, self.now,
        )
        self._events = [event for event in self._events if event[2] != "transfer_finish"]
        for job in self._active_transfers.values():
            self._events.append((
                job.predicted_finish_s, next(self._event_counter), "transfer_finish", job.transfer_id,
            ))
        heapq.heapify(self._events)
        self._communication_changed = False
