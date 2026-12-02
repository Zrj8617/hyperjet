"""拆分已保存GAE与飞行标准差的局部损失梯度。"""

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from methods_v2.learning.valuenorm import ValueNorm


def save_json(path, value):
    """保存本轮数值和来源。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def shift_steps(values, lag):
    """回合内向前取值，回合末补零。"""
    result = np.zeros_like(values)
    if lag == 0:
        return values.copy()
    result[:, :-lag] = values[:, lag:]
    return result


def main():
    """只读旧样本和冻结ValueNorm，不采样或更新参数。"""
    started = time.time()
    torch.set_num_threads(1)
    out = ROOT / "output/checks/discount_1202"
    out.mkdir(parents=True, exist_ok=True)
    baseline = {key: subprocess.check_output(["git", "-c", "core.autocrlf=true", *command], cwd=ROOT, text=True)
                for key, command in (("branch", ["branch", "--show-current"]),
                                     ("head", ["rev-parse", "HEAD"]),
                                     ("status", ["status", "--short"]))}
    baseline.update(command=[sys.executable, "-B", *sys.argv], started=started)
    save_json(out / "baseline.json", baseline)
    source = ROOT / "output/checks/flight_gradient_1201"
    old = json.loads((source / "summary.json").read_text())
    samples = np.load(source / "samples.npz")
    checkpoint = torch.load(old["source"], map_location="cpu", weights_only=False)
    normalizer = ValueNorm(1)
    normalizer.load_state_dict(checkpoint["value_normalizer"])
    episodes = len(old["episodes"])
    values = normalizer.denormalize(samples["value_preds"]).reshape(episodes, -1)
    raw_advantage = samples["returns"].reshape(values.shape) - values
    denominator = float(raw_advantage.std() + 1e-5)
    normalized = (raw_advantage - raw_advantage.mean()) / denominator
    advantage = raw_advantage.astype(np.float64)
    values = values.astype(np.float64)
    gamma, lam = old["gamma"], old["gae_lambda"]
    factor = gamma * lam
    td = advantage - factor * shift_steps(advantage, 1)
    rewards = td + values - gamma * shift_steps(values, 1)
    next_value = gamma * shift_steps(values, 1)
    parts = {"current_reward_minus_value": rewards - values,
             "next_value": next_value}
    groups = (("td_lag1", 1, 2), ("td_lag2", 2, 3),
              ("td_lag3_4", 3, 5), ("td_lag5_9", 5, 10),
              ("td_lag10_plus", 10, values.shape[1]))
    for name, first, last in groups:
        parts[name] = sum((factor ** lag) * shift_steps(td, lag) for lag in range(first, last))
    reconstruction_error = float(np.max(np.abs(sum(parts.values()) - advantage)))
    normalized_error = float(np.max(np.abs(np.repeat(normalized.reshape(-1, 1), 5, axis=0)
                                                   - samples["advantages"])))
    assert reconstruction_error < 1e-10 and normalized_error < 1e-6
    shape = (episodes, values.shape[1], 5, 2)
    residual = (samples["actions"] - samples["means"]).reshape(shape)
    std = np.asarray(old["std"], dtype=np.float32)
    score = ((residual / std) ** 2 - 1).astype(np.float64)

    def gradient(signal):
        return -(signal[..., None, None] * score).mean(axis=(0, 1, 2))

    reports, signals = {}, {}
    for name, value in parts.items():
        centered = (value - value.mean()) / denominator
        signals[name] = centered
        reports[name] = dict(raw_mean=float(value.mean()), centered_std=float(value.std()),
                             ppo_log_std_gradient=gradient(centered).tolist(),
                             per_episode_gradient=[(-(centered[i, :, None, None] * score[i])).mean(axis=(0, 1)).tolist()
                                                   for i in range(episodes)])
    gradient_total = gradient(normalized)
    gradient_sum = sum(gradient(signal) for signal in signals.values())
    gradient_reference_error = float(np.max(np.abs(gradient_total - old["ppo_gradient"])))
    gradient_sum_error = float(np.max(np.abs(gradient_sum - gradient_total)))
    assert gradient_reference_error < 1e-6 and gradient_sum_error < 1e-6
    reward_errors = [float(rewards[i].sum() - row["episode_return"])
                     for i, row in enumerate(old["episode_metrics"])]
    assert max(abs(value) for value in reward_errors) < 1e-3
    lag_mass = np.array([np.abs((factor ** lag) * shift_steps(td, lag)).sum()
                         for lag in range(values.shape[1])])
    future = next_value + factor * shift_steps(advantage, 1)
    current = parts["current_reward_minus_value"]
    result = dict(source_samples=str(source / "samples.npz"), checkpoint=old["source"],
                  episodes=old["episodes"], gamma=gamma, gae_lambda=lam,
                  advantage_std=float(raw_advantage.std()), decomposition=reports,
                  ppo_log_std_gradient=gradient_total.tolist(),
                  gradient_reference_error=gradient_reference_error,
                  gradient_sum_error=gradient_sum_error, reconstruction_error=reconstruction_error,
                  normalized_advantage_error=normalized_error,
                  inferred_reward_episode_sum_errors=reward_errors,
                  current_std=float(current.std()), future_std=float(future.std()),
                  current_future_correlation=float(np.corrcoef(current.ravel(), future.ravel())[0, 1]),
                  td_absolute_mass_first3=float(lag_mass[:3].sum() / lag_mass.sum()),
                  td_absolute_mass_first5=float(lag_mass[:5].sum() / lag_mass.sum()),
                  weights=[dict(lag=lag, discounted_reward=gamma ** lag, gae_td=factor ** lag)
                           for lag in (0, 1, 2, 3, 5, 10)],
                  elapsed_s=time.time() - started,
                  scope="原4回合、gamma=.5不变；奖励与TD由保存的GAE反解，非独立逐隙原始奖励。梯度仅指PPO起点log_std，不含熵、Adam或均值网络梯度；分项中心化后相加，标准差和梯度绝对值占比不具可加性。下一状态价值已包含未来预测，不能将TD尾项小解释为全部长期信息消失。未做新采样、重训或不同gamma性能因果比较。")
    save_json(out / "summary.json", result)
    np.savez_compressed(out / "decomposition.npz", values=values, advantages=advantage,
                        inferred_rewards=rewards, inferred_td=td, **parts)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
