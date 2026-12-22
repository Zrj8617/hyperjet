"""同构无人机集合的位置、飞行与推进能耗。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..contracts import FlightActions
from ..settings import RegionConfig, UAVConfig


def limit_flight(actions: FlightActions) -> FlightActions:
    """按原方向把归一化指令限制在单位圆盘内。"""
    return actions / np.maximum(1., np.linalg.norm(actions, axis=1, keepdims=True))


@dataclass(frozen=True)
class Flight:
    """单机水平指令与实际速度向量（m/s）、越界和推进能耗。"""

    command_mps: tuple[float, float]
    actual_mps: tuple[float, float]
    out_of_bounds: bool
    excess_m: float
    energy_j: float


@dataclass
class UAV:
    """全部 UAV 的三维位置；编号等于数组下标。"""

    positions: NDArray[np.float64]

    @classmethod
    def create(
        cls, config: UAVConfig, region: RegionConfig, rng: np.random.Generator
    ) -> "UAV":
        """用场景流在地图内均匀采样位置，高度固定。"""
        positions = np.empty((config.count, 3))
        positions[:, :2] = rng.uniform(0.0, region.side_length_m, (config.count, 2))
        positions[:, 2] = config.altitude_m
        return cls(positions)

    def apply_flight_actions(
        self, actions: FlightActions, config: UAVConfig, region: RegionConfig
    ) -> tuple[Flight, ...]:
        """沿限速指令飞到终点或最先碰到的边界，按完整指令计费。"""
        command = limit_flight(actions) * config.max_speed
        delta = command * config.flight_duration_s
        start = self.positions[:, :2]
        target = start + delta
        beyond = (target < 0) | (target > region.side_length_m)
        # 只有越界轴需要求交点，取两轴中更早离开地图的比例。
        edge = np.where(delta > 0, region.side_length_m, 0.)
        ratios = np.divide(edge - start, delta, out=np.ones_like(delta), where=beyond)
        fraction = ratios.min(axis=1, keepdims=True)
        end = np.clip(start + fraction * delta, 0., region.side_length_m)
        actual = (end - start) / config.flight_duration_s
        excess = np.linalg.norm(target - end, axis=1)
        start[:] = end
        energy = self.propulsion_power(np.linalg.norm(command, axis=1), config) * config.flight_duration_s
        return tuple(
            Flight(tuple(cmd), tuple(moved), bool(out), float(meters), float(joules))
            for cmd, moved, out, meters, joules in zip(command, actual, beyond.any(axis=1), excess, energy)
        )

    @staticmethod
    def propulsion_power( # 计算推进功率
        speed: float | NDArray[np.float64], config: UAVConfig
    ) -> float | NDArray[np.float64]:
        """按水平速度大小（m/s）计算旋翼推进功率（W）。"""
        profile = config.profile_power_w * (1.0 + 3.0 * speed**2 / config.tip_speed**2)
        induced = config.induced_power_w * (
            np.sqrt(1.0 + speed**4 / (4.0 * config.hover_induced_speed**4))
            - speed**2 / (2.0 * config.hover_induced_speed**2)
        ) ** 0.5
        drag = (
            0.5 * config.drag_ratio * config.air_density
            * config.rotor_solidity * config.rotor_area * speed**3
        )
        return profile + induced + drag
