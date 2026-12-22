"""从实验种子与回合编号派生独立环境随机流。"""

import numpy as np


class RandomStreams:
    """分别供场景、移动、到达、DAG 内容和截止时长使用的生成器。"""

    def __init__(self, seed: int, episode: int):
        """按固定顺序派生本回合的随机流。"""
        scene, mobility, arrival, dag, deadline = np.random.SeedSequence(
            [seed, episode]
        ).spawn(5)
        self.scene = np.random.default_rng(scene)
        self.mobility = np.random.default_rng(mobility)
        self.arrival = np.random.default_rng(arrival)
        self.dag = np.random.default_rng(dag)
        self.deadline = np.random.default_rng(deadline)
