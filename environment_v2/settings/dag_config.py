"""DAG 拓扑、数据量与计算量生成参数的 TOML 读取。"""

from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class DAGConfig:
    """DAG 拓扑、数据量与计算量生成参数。"""

    min_tasks: int
    max_tasks: int
    max_levels: int
    max_parents: int
    min_input_bits: float
    max_input_bits: float
    min_output_bits: float
    max_output_bits: float
    min_cycles: float
    max_cycles: float
    base_unit_bits: float
    min_task_constant: float
    max_task_constant: float
    linear_probability: float
    log_probability: float
    squared_log_probability: float

    @classmethod
    def from_toml(cls, path: str | Path) -> "DAGConfig":
        """从 TOML 的 dag 段直接构造配置。"""
        with Path(path).open("rb") as file:
            data = tomllib.load(file)["dag"]
        return cls(**data)
