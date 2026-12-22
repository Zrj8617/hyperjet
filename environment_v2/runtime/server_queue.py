"""UAV 和 UE 共用的单核 FIFO 计算队列。"""
#管理计算资源
from collections import deque
from dataclasses import dataclass, field

from ..types import TaskKey
from .task_runtime import TaskRuntime


@dataclass(frozen=True)
class ComputeRecord:
    """一次计算的任务键和起止时刻。"""

    task_key: TaskKey # 记录当前正在执行的子任务编号
    start_time_s: float
    finish_time_s: float


@dataclass
class ServerState:
    """一个单核执行节点，UE 的计算能耗系数取零。"""

    frequency_hz: float
    kappa: float
    queued: deque[TaskRuntime] = field(default_factory=deque)
    running: ComputeRecord | None = None

    def enqueue(self, task: TaskRuntime) -> None:
        """将输入已经到齐的子任务追加到队尾。"""
        self.queued.append(task)

    def dispatch(self, now: float) -> ComputeRecord | None:
        """单核空闲时启动队首并计算完成时刻。"""
        if self.running is not None or not self.queued:
            return None
        task = self.queued.popleft()
        self.running = ComputeRecord(# 记录当前正在执行的子任务编号
            task.key, now, now + task.cpu_cycles / self.frequency_hz,
        )
        return self.running

    def finish(self) -> ComputeRecord: # 释放CPU并返回刚完成的计算记录
        """释放单核并返回刚完成的计算记录。"""
        record = self.running
        self.running = None
        return record

    def backlog_s(self, now: float) -> float:
        """返回当前运行剩余和已排队工作共需的计算秒数。"""
        remaining = self.running.finish_time_s - now if self.running else 0.0
        return remaining + sum(task.cpu_cycles for task in self.queued) / self.frequency_hz
