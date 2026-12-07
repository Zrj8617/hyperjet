"""按回合缓存连续时隙、抽样及统计复用情况。"""

from collections import OrderedDict
from copy import copy, deepcopy

import numpy as np
import torch

from .buffer import FlightRolloutBuffer, PlacementRolloutBuffer, JointRolloutBuffer


class SlotOrder:
    """保持已抽样的时隙顺序，不重复打乱缓存记录。"""

    def permutation(self, size):
        """返回与抽样列表相同的行顺序。"""
        return np.arange(size)


def count_bytes(record):
    """计算一条记录里 NumPy 数组实际占用的字节数。"""
    seen = set()

    def count(value):
        if isinstance(value, np.ndarray):
            if id(value) in seen:
                return 0
            seen.add(id(value))
            return value.nbytes
        if isinstance(value, dict):
            return sum(count(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return sum(count(v) for v in value)
        if hasattr(value, "__dict__"):
            return count(vars(value))
        return 0

    return count(record)


class ReplayBuffer:
    """按回合保存真实转移，按时隙容量淘汰最旧轨迹。"""

    def __init__(self, capacity=10000, args=None):
        """建立按入队顺序保存的回合字典。"""
        self.capacity, self.args = capacity, args
        self.episodes = OrderedDict()
        self.slot_count = self.bytes = 0
        self.sequence_length = args.sequence_length
        self.retired_count = self.retired_uses = self.retired_max = 0

    def add(self, sample, reward, next_state, done, step, version, next_inputs=None, *, env_id, episode, slot):
        """逐步追加真实转移，超容量时整条淘汰最早入队的轨迹。"""
        record = deepcopy(sample)
        record.update(reward=float(reward), next_state=next_state.copy(), done=bool(done),
                      step=step, version=version, uses=0, env_id=env_id, episode=episode, slot=slot)
        if next_inputs is not None:
            record["next_inputs"] = deepcopy({key: next_inputs[key] for key in ("global_graph", "global_stats")})
        if slot == 0:
            self.episodes[episode] = dict(records=[], bytes=0)
        trajectory = self.episodes[episode]
        trajectory["records"].append(record)
        size = count_bytes(record)
        trajectory["bytes"] += size
        self.bytes += size
        self.slot_count += 1
        while self.slot_count > self.capacity:
            _, oldest = self.episodes.popitem(last=False)
            records = oldest["records"]
            uses = [record["uses"] for record in records]
            self.slot_count -= len(records)
            self.bytes -= oldest["bytes"]
            self.retired_count += len(records)
            self.retired_uses += sum(uses)
            self.retired_max = max(self.retired_max, max(uses))

    def sample(self, size, rng, step, version):
        """无放回抽合格轨迹，每条取一个连续片段并按原顺序打包。"""
        length = self.sequence_length
        eligible = [episode for episode, trajectory in self.episodes.items()
                    if len(trajectory["records"]) >= length]
        samples, segments = [], []
        for index in rng.choice(len(eligible), size, replace=False):
            episode = eligible[index]
            records = self.episodes[episode]["records"]
            start = int(rng.integers(len(records) - length + 1))
            segments.append((episode, start))
            samples.extend(records[start:start + length])
        slot_count = len(samples)
        for record in samples:
            record["uses"] += 1
        joint = self.args.flight == "actor" and self.args.placement == "actor"
        cls = JointRolloutBuffer if joint else (FlightRolloutBuffer if self.args.flight == "actor" else PlacementRolloutBuffer)
        packing_args = copy(self.args)
        packing_args.num_mini_batch = 1
        packer = cls(packing_args)
        packer.samples = samples
        packer.returns = packer.value_preds = np.zeros((slot_count, 1), dtype=np.float32)
        batch = next(packer.feed_forward_generator(np.zeros((slot_count, 1), dtype=np.float32), SlotOrder()))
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
        stats = dict(sequence_count=size, sequence_length=length,
                     sampled_slots=slot_count, unique_sampled_slots=slot_count,
                     valid_trajectories=len(eligible), sample_age_mean=float(np.mean(ages)), sample_age_max=max(ages),
                     policy_age_mean=float(np.mean(versions)), policy_age_max=max(versions),
                     sampled_uses_mean=float(np.mean([s["uses"] for s in samples])),
                     retired_count=self.retired_count,
                     retired_uses_mean=self.retired_uses / max(1, self.retired_count),
                     retired_uses_max=self.retired_max)
        return batch, stats, segments

    def memory_bytes(self):
        """返回入队的 NumPy 数组字节数。"""
        return self.bytes
