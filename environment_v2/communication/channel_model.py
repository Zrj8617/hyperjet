"""由三维位置计算平均信道增益，并按分配的功率与带宽计算速率。"""
#模型只考虑了热噪声，没有加干扰（其他 UAV、其他 UE 的同频干扰），属于简化模型
from enum import Enum
import math

import numpy as np
from numpy.typing import NDArray

from ..settings import ChannelConfig


class LinkType(str, Enum):
    """地对空、空对空和空对地三类有向链路。"""

    GROUND_TO_AIR = "ground_to_air"
    AIR_TO_AIR = "air_to_air"
    AIR_TO_GROUND = "air_to_ground"


class ChannelModel:
    """提供 LoS/NLoS 平均信道增益、接收功率与香农速率。"""

    def __init__(self, config: ChannelConfig):
        """保存信道配置，将噪声谱密度和接收功率门限换算为线性值。"""
        self.config = config
        self.noise_density_w_per_hz = (
            10 ** ((config.noise_density_dbm_per_hz - 30) / 10)
        )
        self.min_received_power_w = 10 ** ((config.min_received_power_dbm - 30) / 10)

    def average_channel_gain(
        self,
        tx_position: NDArray[np.float64],
        rx_position: NDArray[np.float64],
        link_type: LinkType,
    ) -> float:
        """由三维位置与链路类型返回平均功率增益。"""
        displacement = rx_position - tx_position
        distance = math.sqrt(max(float(displacement @ displacement), 1e-12))
        loss_db = 20 * math.log10(4 * math.pi * self.config.carrier_hz * distance / 299792458)
        if link_type == LinkType.AIR_TO_AIR:
            los = 1.
        else:
            elevation = math.degrees(math.atan2(abs(displacement[2]), math.hypot(*displacement[:2])))
            alpha = self.config.los_alpha
            los = 1 / (1 + alpha * math.exp(-self.config.los_beta * (elevation - alpha)))
        loss_db += los * self.config.los_loss_db + (1 - los) * self.config.nlos_loss_db
        return 10 ** (-loss_db / 10)

    def received_power_w(
        self,
        tx_position: NDArray[np.float64],
        rx_position: NDArray[np.float64],
        power_w: float,
        link_type: LinkType,
    ) -> float:
        """返回发送功率乘以平均信道增益得到的接收功率（W）。"""
        return power_w * self.average_channel_gain(
            tx_position, rx_position, link_type,
        )

    def rate_bps(self, channel_gain: float, power_w: float, bandwidth_hz: float) -> float:
        """按给定增益、发送功率（W）和带宽（Hz）返回速率（bit/s）。"""
        return bandwidth_hz * math.log2(
            1.0 + power_w * channel_gain / (self.noise_density_w_per_hz * bandwidth_hz)
        )
