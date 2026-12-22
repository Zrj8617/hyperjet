"""按回合缓存连续时隙、抽样及统计复用情况。"""

from array import array
from collections import OrderedDict
from pathlib import Path
import pickle
from shutil import copyfile
from time import perf_counter
import zlib
from copy import copy, deepcopy

import numpy as np
import torch

from .buffer import FlightRolloutBuffer, PlacementRolloutBuffer, JointRolloutBuffer, pack_segments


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


class DiskReplay:
    """按全局局号追加压缩转移，只常驻各步文件偏移和淘汰计数。"""

    def __init__(self, directory, args, episode_slots, saved=None):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True)
        self.capacity = args.buffer_capacity
        self.length = args.sequence_length
        self.episode_slots = episode_slots
        self.offsets = OrderedDict()
        self.slot_count = self.bytes = self.retired_count = 0
        if saved is not None:
            self.offsets = OrderedDict((k, array("Q", v)) for k, v in saved["offsets"].items())
            self.retired_count = saved["retired_count"]
            self.slot_count = sum(len(v) - 1 for v in self.offsets.values())
            self.bytes = sum(v[-1] for v in self.offsets.values())
            self._copy_pool(Path(saved["directory"]), self.directory)

    def _copy_pool(self, source, target):
        for episode, offsets in self.offsets.items():
            name = f"{episode}.bin"
            # 已封口轨迹只读共享，未完轨迹独立复制，续写不影响原断点。
            if len(offsets) == self.episode_slots + 1:
                (target / name).hardlink_to(source / name)
            else:
                copyfile(source / name, target / name)

    def snapshot(self, directory):
        """保留当前有效轨迹，独立于后续追加及 FIFO 淘汰。"""
        directory.mkdir(parents=True)
        self._copy_pool(self.directory, directory)
        return dict(directory=str(directory.resolve()), offsets=self.offsets,
                    retired_count=self.retired_count)

    def append(self, sample):
        """每步独立无损压缩，按首次入池的顺序整局淘汰。"""
        episode = sample["episode"]
        if sample["slot"] == 0:
            self.offsets[episode] = array("Q", [0])
        offsets = self.offsets[episode]
        data = zlib.compress(pickle.dumps(sample, protocol=5), level=1)
        with (self.directory / f"{episode}.bin").open("ab") as stream:
            stream.write(data)
        offsets.append(offsets[-1] + len(data))
        self.bytes += len(data)
        self.slot_count += 1
        if self.slot_count > self.capacity:
            first, old = self.offsets.popitem(last=False)
            (self.directory / f"{first}.bin").unlink()
            self.slot_count -= len(old) - 1
            self.retired_count += len(old) - 1
            self.bytes -= old[-1]

    def read(self, episode, start, length):
        """按步偏移一次读取一个片段，保留变长节点和行为概率。"""
        offsets = self.offsets[episode]
        first = offsets[start]
        with (self.directory / f"{episode}.bin").open("rb") as stream:
            stream.seek(first)
            data = memoryview(stream.read(offsets[start + length] - first))
        return [pickle.loads(zlib.decompress(data[offsets[t]-first:offsets[t+1]-first]))
                for t in range(start, start + length)]

    def sample(self, size, rng, version):
        """均匀抽取不同轨迹，各取一段连续转移，段尾可到当前最后一步。"""
        started = perf_counter()
        eligible = [k for k, v in self.offsets.items() if len(v) > self.length]
        segments, samples = [], []
        for episode in rng.choice(eligible, size, replace=False).tolist():
            start = int(rng.integers(len(self.offsets[episode]) - self.length))
            segments.append((episode, start))
            samples.extend(self.read(episode, start, self.length))
        read_s = perf_counter() - started
        batch = pack_segments(samples)
        ages = version - batch["version"].numpy()
        stats = dict(segments=segments, valid_trajectories=len(eligible),
                     policy_age_min=int(ages.min()), policy_age_max=int(ages.max()),
                     policy_age_mean=float(ages.mean()), read_s=read_s,
                     packing_s=perf_counter()-started-read_s)
        return batch, stats
