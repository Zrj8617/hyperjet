"""近期时隙环形缓存、均匀抽样及复用统计。"""

import numpy as np
import torch

from copy import copy, deepcopy
from .buffer import FlightRolloutBuffer, PlacementRolloutBuffer, JointRolloutBuffer


class SlotOrder:
    """保持已抽样的时隙顺序，不重复打乱缓存记录。"""

    def permutation(self, size):
        """返回与抽样列表相同的行顺序。"""
        return np.arange(size)


class ReplayBuffer:
    """以完整时隙为单位保存变长任务和真实状态转移。"""

    def __init__(self, capacity=200, args=None):
        """建立固定容量环形槽位。"""
        self.capacity, self.args = capacity, args
        self.records = []
        self.cursor = 0
        self.retired_count = self.retired_uses = self.retired_max = 0

    def add(self, sample, reward, next_state, done, step, version, next_inputs=None):
        """复制采样时数据，覆盖最旧槽位并累计终身使用次数。"""
        record = deepcopy(sample)
        record.update(reward=float(reward), next_state=next_state.copy(), done=bool(done),
                      step=step, version=version, uses=0)
        if next_inputs is not None:
            record["next_inputs"] = deepcopy({k:next_inputs[k] for k in ("global_graph","global_stats")})
        if len(self.records) < self.capacity:
            self.records.append(record)
        else:
            old = self.records[self.cursor]
            self.retired_count += 1
            self.retired_uses += old["uses"]
            self.retired_max = max(self.retired_max, old["uses"])
            self.records[self.cursor] = record
        self.cursor = (self.cursor + 1) % self.capacity

    def sample(self, size, rng, step, version):
        """无放回抽时隙，保留每个时隙的全部 UAV 和任务。"""
        indices = rng.choice(len(self.records), size, replace=False)
        samples = [self.records[i] for i in indices]
        for record in samples:
            record["uses"] += 1
        joint = self.args.flight == "actor" and self.args.placement == "actor"
        cls = JointRolloutBuffer if joint else (FlightRolloutBuffer if self.args.flight == "actor" else PlacementRolloutBuffer)
        packing_args = copy(self.args)
        packing_args.num_mini_batch = 1
        packer = cls(packing_args)
        packer.samples = samples
        packer.returns = packer.value_preds = np.zeros((size,1),dtype=np.float32)
        batch = next(packer.feed_forward_generator(np.zeros((size,1),dtype=np.float32),SlotOrder()))
        batch.update(next_states=torch.from_numpy(np.stack([s["next_state"] for s in samples])),
                     rewards=torch.tensor([[s["reward"]] for s in samples], dtype=torch.float32),
                     dones=torch.tensor([[s["done"]] for s in samples], dtype=torch.float32),
                     task_counts=torch.tensor([len(s.get("owners", ())) for s in samples], dtype=torch.long))
        if self.args.critic == "hgnn":
            batch["next_global_graphs"] = [s["next_inputs"]["global_graph"] if not s["done"] else s["global_graph"] for s in samples]
            batch["next_global_stats"] = torch.from_numpy(np.stack([
                s["next_inputs"]["global_stats"] if not s["done"] else np.zeros_like(s["global_stats"]) for s in samples]))
        ages = [step - s["step"] for s in samples]
        versions = [version - s["version"] for s in samples]
        stats = dict(sample_age_mean=float(np.mean(ages)), sample_age_max=max(ages),
                     policy_age_mean=float(np.mean(versions)), policy_age_max=max(versions),
                     sampled_uses_mean=float(np.mean([s["uses"] for s in samples])),
                     retired_count=self.retired_count,
                     retired_uses_mean=self.retired_uses / max(1, self.retired_count),
                     retired_uses_max=self.retired_max)
        return batch, stats, indices

    def memory_bytes(self):
        """返回缓存 NumPy 数组实际字节数。"""
        seen = set()
        def count(value):
            if isinstance(value, np.ndarray):
                if id(value) in seen: return 0
                seen.add(id(value))
                return value.nbytes
            if isinstance(value, dict): return sum(count(v) for v in value.values())
            if isinstance(value, (list, tuple)): return sum(count(v) for v in value)
            if hasattr(value, "__dict__"): return count(vars(value))
            return 0
        return sum(count(s) for s in self.records)
