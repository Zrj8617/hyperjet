"""时隙、到达窗口、截止秒数与回传开关的 TOML 读取。"""

from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class SchedulingConfig:
    """时隙、到达窗口、截止秒数与回传开关。"""

    slot_duration_s: float
    arrival_slots: int
    deadline_s: float
    result_return: bool
    min_deadline_s: float = 3.0
    max_deadline_s: float = 5.0

    @property
    def episode_slots(self) -> int:
        """回合在最后一个到达时隙末结束。"""
        return self.arrival_slots

    @classmethod
    def from_toml(cls, path: str | Path) -> "SchedulingConfig":
        """从 TOML 的 scheduling 段直接构造配置。"""
        with Path(path).open("rb") as file:
            data = tomllib.load(file)["scheduling"]
        return cls(**data)
