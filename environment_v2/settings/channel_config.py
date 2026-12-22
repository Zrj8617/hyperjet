"""共享带宽、噪声、覆盖与 LoS/NLoS 传播参数的 TOML 读取。"""

from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class ChannelConfig:
    """共享带宽、噪声、覆盖与 LoS/NLoS 传播参数。"""

    total_bandwidth_hz: float
    carrier_hz: float
    los_loss_db: float
    nlos_loss_db: float
    noise_density_dbm_per_hz: float
    min_received_power_dbm: float
    los_alpha: float
    los_beta: float
    # 固定距离的覆盖对照显式指定此项，主场景使用接收功率。
    air_range_m: float | None = None

    @classmethod
    def from_toml(cls, path: str | Path) -> "ChannelConfig":
        """从 TOML 的 channel 段直接构造配置。"""
        with Path(path).open("rb") as file:
            data = tomllib.load(file)["channel"]
        return cls(**data)
