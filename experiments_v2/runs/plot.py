"""把多个正式实验的评估曲线和训练健康度画在同一组图中。"""

import argparse
import csv
import json
from pathlib import Path
import tomllib

import matplotlib.pyplot as plt
import numpy as np


BASELINE_COLORS = {
    "random": "0.45", "local": "tab:brown", "greedy": "tab:green", "heft": "tab:red",
}
SEGMENT_FIELDS = (
    ("covered_share", "Covered DAG share"),
    ("speed_mps", "Mean speed / (m/s)"),
    ("user_cosine", "User direction cosine"),
    ("lost_share", "Lost UAV share"),
    ("crowded_share", "Crowded UAV share"),
    ("empty_hotspot_share", "Empty hotspot share"),
)


def load_seed_rows(run, seed=None, max_update=None):
    """读取选定种子的完整日志行，保留原更新号并统一训练指标来源。"""
    rows = {}
    for seed_path in sorted(run.glob("seed*" if seed is None else f"seed{seed}")):
        if not seed_path.is_dir():
            continue
        kinds = {}
        with (seed_path / "metrics.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                # 在线日志可能正在写入末行，只读取已换行的完整记录。
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if max_update is not None and row.get("update", 0) > max_update:
                    continue
                if row["kind"] == "update" and "epochs" in row:
                    # 同一批五轮等权，动作数也按单批记。
                    epochs = row.pop("epochs")
                    for key in ("flight_entropy", "placement_entropy", "value_loss",
                                "flight_loss", "placement_loss", "actor_norm", "critic_norm",
                                "flight_clip", "placement_clip", "placement_count"):
                        row[key] = sum(e[key] for e in epochs) / len(epochs)
                    row.update(actor_grad_norm=row["actor_norm"], critic_grad_norm=row["critic_norm"],
                               flight_clip_fraction=row["flight_clip"], placement_clip_fraction=row["placement_clip"],
                               placement_tasks=row["placement_count"])
                kinds.setdefault(row["kind"], []).append(row)
        config = kinds["configuration"][-1]
        if config.get("command") == "baselines":
            rows[seed_path.name] = kinds
            continue
        online = "method" not in config
        method = config if online else config["method"]
        environment = config.get("environment", {})
        environment_source = "metrics.jsonl configuration.environment"
        if online:
            scheduling_path = seed_path / "config/scheduling.toml"
            # 早期在线实验只在实验根目录保存配置。
            if not scheduling_path.exists():
                scheduling_path = run / "config/scheduling.toml"
            with scheduling_path.open("rb") as stream:
                environment = {"scheduling": tomllib.load(stream)["scheduling"]}
            environment_source = str(scheduling_path)
        for kind in ("update", "prefill", "train_episode", "evaluation", "evaluation_episode"):
            for row in kinds.get(kind, []):
                if not online and "env_steps" not in row:
                    row["env_steps"] = (row["update"] * method["episodes_per_update"]
                                        * environment["scheduling"]["arrival_slots"])
                row["_episodes"] = method["evaluation_episodes"] if kind == "evaluation" else (
                    method["episodes_per_update"] if kind == "update" and not online else 1)
        kinds["train"] = group_episodes(kinds.get("train_episode", [])) if online else kinds.get("update", [])
        x_axis = "env_steps" if online else "update"
        for kind in ("update", "evaluation", "train"):
            for row in kinds.get(kind, []):
                row["_x"] = row[x_axis]
        kinds["_meta"] = dict(source=str(seed_path / "metrics.jsonl"), online=online,
                              method=method, environment=environment, x_axis=x_axis,
                              environment_source=environment_source,
                              budget_source="logged env_steps (includes prefill)" if online else
                              "update * saved episodes_per_update * saved arrival_slots")
        rows[seed_path.name] = kinds
    return rows


def group_episodes(records):
    """合并同一环境步完成的回合，时延按DAG计数、回报和能耗按回合平均。"""
    groups = {}
    for row in records:
        groups.setdefault(row["env_steps"], []).append(row)
    result = []
    totals = ("offers", "completed", "timed_out", "total_delay_s", "covered_offers",
              "covered_completed", "uncovered_offers", "uncovered_completed", "covered_tasks")
    for step, episodes in sorted(groups.items()):
        row = dict(update=max(item["update"] for item in episodes), env_steps=step,
                   _episodes=len(episodes))
        for field in totals:
            if all(field in item for item in episodes):
                row[field] = sum(item[field] for item in episodes)
        for field in ("episode_return", "flight_energy_j"):
            if all(field in item for item in episodes):
                row[field] = float(np.mean([item[field] for item in episodes]))
        for field, numerator, denominator in (
            ("average_delay_s", "total_delay_s", "offers"),
            ("on_time_rate", "completed", "offers"),
            ("covered_share", "covered_offers", "offers"),
            ("covered_on_time_rate", "covered_completed", "covered_offers"),
        ):
            if numerator in row and row.get(denominator, 0):
                row[field] = row[numerator] / row[denominator]
        result.append(row)
    return result


def prepare_runs(runs, x_axis="auto", max_env_steps=None):
    """选择横轴；跨流程统一环境步预算，只截取已有数据、不插值。"""
    modes = {kinds["_meta"]["online"] for _, seeds in runs for kinds in seeds.values()}
    if x_axis == "auto":
        x_axis = "env_steps" if True in modes else "update"
    if len(modes) > 1 and x_axis != "env_steps":
        raise ValueError("跨训练流程比较须使用 --x-axis env_steps，更新次数不能等同采样预算")
    budget = max_env_steps
    if len(modes) > 1:
        ends = [max((row["env_steps"] for row in kinds.get("update", [])), default=0)
                for _, seeds in runs for kinds in seeds.values()]
        budget = min(ends + ([budget] if budget is not None else []))
    for _, seeds in runs:
        for kinds in seeds.values():
            kinds["_meta"].update(x_axis=x_axis, max_env_steps=budget)
            for kind in ("update", "prefill", "train_episode", "evaluation", "evaluation_episode", "train"):
                selected = [row for row in kinds.get(kind, [])
                            if budget is None or row["env_steps"] <= budget]
                for row in selected:
                    row["_x"] = row[x_axis]
                kinds[kind] = selected
    return dict(x_axis=x_axis, max_env_steps=budget, cross_flow=len(modes) > 1,
                alignment="shared budget ceiling; observed points only; no interpolation")


def axis_label(runs):
    """返回当前数据的真实横轴单位。"""
    kinds = next(iter(runs[0][1].values()))
    return "Environment steps" if kinds.get("_meta", {}).get("x_axis") == "env_steps" else "Update"


def mark_missing(axis, names=None):
    """标明未记录的系列，不把缺失字段解释成零或固定动作。"""
    if names or not axis.lines:
        text = "Not recorded" + (": " + ", ".join(names) if names else "")
        axis.text(0.02, 0.97, text, transform=axis.transAxes, va="top", fontsize=8, wrap=True)


def aggregate(seed_rows, kind, field):
    """仅聚合各种子共同记录的横轴点，不补造缺失数据。"""
    result = aggregate_available(seed_rows, kind, field)
    return result if result is not None else (np.array([]), np.array([]), np.array([]))


def plot_series(axis, updates, mean, std, label, color, linestyle="-"):
    """单种子画线，多种子增加均值标准差阴影。"""
    axis.plot(updates, mean, label=label, color=color, linestyle=linestyle,
              marker="o" if len(updates) == 1 else None, markersize=4)
    if np.any(std):
        axis.fill_between(updates, mean - std, mean + std, alpha=0.16, color=color)


def save_figure(figure, path):
    """保存 PNG 图片。"""
    figure.savefig(path, dpi=180)


def add_baselines(axis, summaries, field):
    """增加四个固定评估基线的水平线。"""
    for name, values in summaries.items():
        axis.axhline(values[field], linestyle=":", linewidth=1.1,
                     color=BASELINE_COLORS.get(values["policy"], "tab:purple"), label=name)


def save_evaluation(output, runs, baselines, field, ylabel, filename):
    """绘制多个方案的一个评估主指标及基线。"""
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    missing = []
    for index, (name, rows) in enumerate(runs):
        updates, mean, std = aggregate(rows, "evaluation", field)
        if len(updates):
            plot_series(axis, updates, mean, std, name, f"C{index}")
        else:
            missing.append(name)
    add_baselines(axis, baselines, field)
    axis.set(xlabel=axis_label(runs), ylabel=ylabel)
    mark_missing(axis, missing)
    axis.grid(alpha=0.25)
    if axis.lines:
        axis.legend(ncol=2, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    figure.tight_layout()
    path = output / filename
    save_figure(figure, path)
    plt.close(figure)
    return path


def save_reward(output, runs, title="Evaluation comparison", filename="reward_comparison.png"):
    """并排比较两组评估指标，只在共同记录的进度计算第二组减第一组。"""
    if len(runs) != 2:
        raise ValueError("--reward-compare需要恰好两个--run来源")
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    panels = (
        ("average_delay_s", "Mean DAG delay / s", 1.0, 1000.0, "ms"),
        ("on_time_rate", "On-time completion rate", 1.0, 100.0, "pp"),
        ("flight_energy_j", "Mean episode flight energy / kJ", 0.001, 1.0, "kJ"),
    )
    common = None
    series = {}
    for field, _, _, _, _ in panels:
        series[field] = [aggregate(rows, "evaluation", field) for _, rows in runs]
        for x, _, _ in series[field]:
            points = set(x)
            common = points if common is None else common & points
    endpoint = max(common) if common else None
    for axis, (field, ylabel, scale, difference_scale, unit) in zip(axes, panels):
        final_values, missing = [], []
        for index, ((name, _), (x, mean, std)) in enumerate(zip(runs, series[field])):
            if not len(x):
                missing.append(name)
                continue
            plot_series(axis, x, mean * scale, std * scale, name, f"C{index}")
            if endpoint is not None:
                value = mean[np.flatnonzero(x == endpoint)[0]] * scale
                axis.plot(endpoint, value, "o", color=f"C{index}", markersize=4)
                final_values.append(value)
        heading = "No shared evaluation point; difference unavailable"
        if endpoint is not None:
            difference = (final_values[1] - final_values[0]) * difference_scale
            heading = f"{axis_label(runs)} {endpoint:g}: second - first = {difference:+.2f} {unit}"
        axis.set(xlabel=axis_label(runs), ylabel=ylabel, title=heading,)
        axis.grid(alpha=0.25)
        mark_missing(axis, missing)
        if axis.lines:
            axis.legend(fontsize=8)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    path = output / filename
    save_figure(figure, path)
    plt.close(figure)
    return path


def save_return(output, seed_rows):
    """在同一张图上绘制各训练种子的原始回合回报。"""
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for index, (seed, kinds) in enumerate(seed_rows.items()):
        rows = [row for row in kinds.get("train", kinds.get("update", [])) if "episode_return" in row]
        if not rows:
            mark_missing(axis, [seed])
            continue
        axis.plot([row.get("_x", row["update"]) for row in rows], [row["episode_return"] for row in rows],
                  color=f"C{index}", linewidth=1.0, label=seed)
    axis.set(xlabel=axis_label([(output.name, seed_rows)]), ylabel="Mean training episode return", title=output.name)
    axis.grid(alpha=0.25)
    if axis.lines:
        axis.legend()
    figure.tight_layout()
    path = output / "training_return.png"
    save_figure(figure, path)
    plt.close(figure)
    return path


def save_coverage(output, runs, baselines):
    """并排绘制覆盖占比与覆盖内完成率。"""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for axis, field, title in zip(
        axes, ("covered_share", "covered_on_time_rate"),
        ("Covered DAG share", "Covered DAG on-time rate"),
    ):
        missing = []
        for index, (name, rows) in enumerate(runs):
            updates, mean, std = aggregate(rows, "evaluation", field)
            if len(updates):
                plot_series(axis, updates, mean, std, name, f"C{index}")
            else:
                missing.append(name)
        add_baselines(axis, baselines, field)
        axis.set(xlabel=axis_label(runs), ylabel=title)
        axis.grid(alpha=0.25)
        mark_missing(axis, missing)
        if axis.lines:
            axis.legend(fontsize=7)
    figure.tight_layout()
    path = output / "evaluation_coverage.png"
    save_figure(figure, path)
    plt.close(figure)
    return path


def moving_average(values, window):
    """计算固定窗口训练回报滑动平均。"""
    return np.convolve(values, np.ones(window) / window, mode="valid")


def aggregate_available(seed_rows, kind, field):
    """按各 seed 都具备的更新编号聚合字段。"""
    series = []
    for kinds in seed_rows.values():
        values = {
            row.get("_x", row["update"]): row[field]
            for row in kinds.get(kind, [])
            if field in row and "update" in row
        }
        if not values:
            return None
        series.append(values)
    if not series:
        return None
    updates = sorted(set.intersection(*(set(values) for values in series)))
    if not updates:
        return None
    values = np.asarray([[seed[update] for update in updates] for seed in series])
    return np.asarray(updates), values.mean(axis=0), values.std(axis=0)


def plot_health_field(axis, runs, fields, title, kind="update"):
    """绘制旧单 actor 或联合模式的一个健康度指标。"""
    missing = []
    for index, (name, rows) in enumerate(runs):
        found = False
        for field, suffix, linestyle in fields:
            result = aggregate_available(rows, kind, field)
            if result is None:
                continue
            updates, mean, std = result
            label = name if not suffix else f"{name} {suffix}"
            plot_series(axis, updates, mean, std, label, f"C{index}", linestyle)
            found = True
        if not found:
            missing.append(name)
    axis.set(xlabel=axis_label(runs), ylabel=title)
    mark_missing(axis, missing)
    axis.grid(alpha=0.25)
    if axis.lines:
        axis.legend(fontsize=7)


def save_health(output, runs, flight_energy=False, direct_output=False):
    """分别输出任务量版或能耗版健康图，右下固定显示完整回合回报。"""
    figure, axes = plt.subplots(3, 3, figsize=(14, 10))
    plot_health_field(axes[0, 0], runs, (("value_loss", "", "-"),), "Value loss")
    plot_health_field(
        axes[0, 1], runs,
        (("flight_entropy", "flight", "-"),
         ("placement_entropy", "placement", "--"),
         ("entropy", "", "-")),
        "Actor entropy",
    )
    if all(k["_meta"]["method"].get("reward_mode") == "v1" for _, seeds in runs for k in seeds.values()):
        plot_health_field(axes[0, 2], runs, (("flight_loss", "flight", "-"),
                                           ("placement_loss", "placement", "--")), "Policy loss")
    else:
        plot_health_field(axes[0, 2], runs, (("flight_approx_kl", "flight", "-"),
                                           ("placement_approx_kl", "placement", "--"),
                                           ("approx_kl", "", "-")), "Approximate KL")
    plot_health_field(
        axes[1, 0], runs,
        (("flight_clip_fraction", "flight", "-"),
         ("placement_clip_fraction", "placement", "--"),
         ("clip_fraction", "", "-")),
        "Clip fraction",
    )
    plot_health_field(
        axes[1, 1], runs,
        (("flight_grad_norm", "flight", "-"),
         ("flight_actor_grad_norm", "flight", "-"),
         ("placement_grad_norm", "placement", "--"),
         ("placement_actor_grad_norm", "placement", "--"),
         ("actor_grad_norm", "", "-")),
        "Actor gradient norm",
    )
    plot_health_field(
        axes[2, 0], runs, (("critic_grad_norm", "", "-"),),
        "Critic gradient norm",
    )
    plot_health_field(
        axes[2, 1], runs,
        (("flight_energy_j" if flight_energy else "placement_tasks", "", "-"),),
        "Training flight energy / (J / episode)" if flight_energy else "Placement tasks per update",
        kind="train" if flight_energy else "update",
    )

    missing_log_std = []
    for index, (name, rows) in enumerate(runs):
        seed_series = []
        for kinds in rows.values():
            values_by_update = {}
            for row in kinds.get("update", []):
                if "flight_log_std" in row:
                    values_by_update[row.get("_x", row["update"])] = np.asarray(
                        row["flight_log_std"], dtype=float,
                    ).mean(axis=0)
            if values_by_update:
                seed_series.append(values_by_update)
        if seed_series and len(seed_series) == len(rows):
            common_updates = sorted(set.intersection(
                *(set(values) for values in seed_series)
            ))
            if common_updates:
                values = np.asarray([
                    [seed[update] for update in common_updates]
                    for seed in seed_series
                ])
                for component, linestyle in ((0, "-"), (1, "--")):
                    plot_series(
                        axes[1, 2],
                        np.asarray(common_updates),
                        values[:, :, component].mean(axis=0),
                        values[:, :, component].std(axis=0),
                        f"{name} dim {component}",
                        f"C{index}",
                        linestyle,
                    )
            else:
                missing_log_std.append(name)
        else:
            missing_log_std.append(name)

    missing_return = []
    for index, (name, rows) in enumerate(runs):
        result = aggregate_available(rows, "train", "episode_return")
        if result is None:
            missing_return.append(name)
            continue
        updates, _, _ = result
        window = min(5, len(updates))
        seed_returns = np.asarray([
            [next(row["episode_return"] for row in kinds["train"]
                  if row.get("_x", row["update"]) == update)
             for update in updates]
            for kinds in rows.values()
        ])
        seed_smoothed = np.asarray([
            moving_average(values, window) for values in seed_returns
        ])
        plot_series(axes[2, 2], updates, seed_returns.mean(axis=0), np.zeros(len(updates)),
                    f"{name} raw", f"C{index}", ":")
        plot_series(
            axes[2, 2], updates[window - 1:],
            seed_smoothed.mean(axis=0), seed_smoothed.std(axis=0),
            f"{name} {window}-point mean", f"C{index}",
        )

    axes[1, 2].set(xlabel=axis_label(runs), ylabel="Mean flight log_std")
    mark_missing(axes[1, 2], missing_log_std)
    axes[2, 2].set(xlabel=axis_label(runs), ylabel="Training return / episode")
    mark_missing(axes[2, 2], missing_return)
    for axis in (axes[1, 2], axes[2, 2]):
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend(fontsize=7)
    variant = "energy" if flight_energy else "tasks"
    figure.suptitle(f"Training health | {variant} | return smoothing: up to 5 observed points")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    path = output / f"training_health_{variant}.png"
    save_figure(figure, path)
    plt.close(figure)
    return path


def save_short_run(output, runs):
    """绘制短跑检查的性能、耗时与内存，不作收敛判断。"""
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    panels = (
        (axes[0, 0], (("average_delay_s", "Delay", "-", "o"),),
         "Training average delay / s", "train"),
        (axes[0, 1], (("on_time_rate", "On-time rate", "-", "o"),
                      ("covered_share", "Covered share", "--", "s")), "Share", "train"),
        (axes[1, 0], (("elapsed_s", "Total", "-", "o"),
                      ("sampling_s", "Sampling", "--", "s"),
                      ("update_s", "PPO update", ":", "^"),
                      ("environment_s", "Environment", "--", "s"),
                      ("learning_s", "Learning", ":", "^")), "Time per update / s", "update"),
    )
    for axis, fields, ylabel, kind in panels:
        missing = []
        for run_index, (name, rows) in enumerate(runs):
            found = False
            for field, label, linestyle, marker in fields:
                result = aggregate_available(rows, kind, field)
                if result is None:
                    continue
                updates, mean, _ = result
                axis.plot(updates, mean, color=f"C{run_index}", linestyle=linestyle,
                          marker=marker, markersize=4, linewidth=1.5,
                          label=label if len(runs) == 1 else f"{name} {label}")
                found = True
            if not found:
                missing.append(name)
        axis.set(xlabel=axis_label(runs), ylabel=ylabel)
        axis.grid(alpha=0.25)
        mark_missing(axis, missing)
        if axis.lines:
            axis.legend(fontsize=8)

    memory_axis = axes[1, 1]
    missing = []
    for run_index, (name, rows) in enumerate(runs):
        found = False
        for field, label, linestyle, marker in (
            ("training_peak_rss_mb", "Training process", "-", "o"),
            ("workers_peak_rss_mb_sum", "Rollout workers", "--", "s"),
        ):
            result = aggregate_available(rows, "update", field)
            if result is None:
                continue
            updates, mean, _ = result
            memory_axis.plot(updates, mean / 1024.0, color=f"C{run_index}",
                             linestyle=linestyle, marker=marker, markersize=4,
                             linewidth=1.5,
                             label=label if len(runs) == 1 else f"{name} {label}")
            found = True
        if not found:
            missing.append(name)
    memory_axis.set(xlabel=axis_label(runs), ylabel="Peak process memory / GiB")
    memory_axis.grid(alpha=0.25)
    mark_missing(memory_axis, missing)
    if memory_axis.lines:
        memory_axis.legend(fontsize=8)
    figure.tight_layout()
    png_path = output / "short_run_summary.png"
    save_figure(figure, png_path)
    plt.close(figure)
    return (png_path,)


def load_references(paths):
    """逐 policy 读取参照，标签注明飞行方式和来源实验。"""
    references = {}
    for path in paths or []:
        data = json.loads(path.read_text(encoding="utf-8"))
        for policy, values in data["policies"].items():
            label = f"{policy}+{data.get('flight', 'random')} ({data['name']})"
            references[label] = dict(values, policy=policy)
    return references


def save_convergence(output, runs, baselines):
    """分开绘制训练与评估时延，末段统计注明真实横轴与采样来源。"""
    figure, axes = plt.subplots(
        2, len(runs), figsize=(5.2 * len(runs), 8), sharey="row", squeeze=False,
    )
    convergence = {}
    for column, (name, seed_rows) in enumerate(runs):
        convergence[name] = {}
        for index, (seed, kinds) in enumerate(seed_rows.items()):
            color, linestyle = f"C{index}", ("-", "--", ":")[index % 3]
            train = [row for row in kinds["train"] if "average_delay_s" in row]
            evaluation = [row for row in kinds["evaluation"] if "average_delay_s" in row]
            for axis, records, smooth in ((axes[0, column], train, True),
                                           (axes[1, column], evaluation, False)):
                if not records:
                    mark_missing(axis, [seed])
                    continue
                x = np.asarray([row["_x"] for row in records])
                values = np.asarray([row["average_delay_s"] for row in records])
                if smooth:
                    axis.plot(x, values, color=color, linewidth=0.8, alpha=0.3)
                    window = min(5, len(values))
                    axis.plot(x[window - 1:], moving_average(values, window),
                              color=color, linestyle=linestyle, linewidth=2, label=seed)
                else:
                    axis.plot(x, values, color=color, linestyle=linestyle,
                              marker="o", markersize=4, label=seed)
            online = kinds["_meta"]["online"]
            stats = dict(x_axis=kinds["_meta"]["x_axis"],
                         training_source="train_episode grouped by env_steps" if online else "update",
                         evaluation_delay_s={str(row["_x"]): row["average_delay_s"] for row in evaluation[-3:]},
                         slope_s_per_10_updates=None, segments=[])
            if not online and len(train) >= 200:
                updates = np.asarray([row["update"] for row in train])
                delays = np.asarray([row["average_delay_s"] for row in train])
                stats["slope_s_per_10_updates"] = float(np.polyfit(updates[-20:], delays[-20:], 1)[0] * 10)
                for first in range(1, int(updates.max()) + 1, 10):
                    selected = (updates >= first) & (updates < first + 10)
                    if selected.sum() == 10:
                        values = delays[selected]
                        stats["segments"].append(dict(start_update=first, end_update=first + 9,
                            values_s=values.tolist(), mean_s=float(values.mean()), std_s=float(values.std())))
            elif online and len(train) >= 20:
                # 在线每点可能含多个完整回合，十点窗口不能称作十次更新。
                for records in (train[-20:-10], train[-10:]):
                    values = np.asarray([row["average_delay_s"] for row in records])
                    stats["segments"].append(dict(start_env_steps=records[0]["env_steps"],
                        end_env_steps=records[-1]["env_steps"], points=len(records),
                        episodes=sum(row["_episodes"] for row in records),
                        values_s=values.tolist(), mean_s=float(values.mean()), std_s=float(values.std())))
            stats["slope_status"] = ("not_applied_to_online_episodes" if online else
                                     "available" if stats["slope_s_per_10_updates"] is not None else "insufficient_updates")
            if len(stats["segments"]) >= 2:
                before, after = stats["segments"][-2:]
                stats.update(last_two_difference_s=after["mean_s"] - before["mean_s"],
                             last_segment_std_s=after["std_s"])
            convergence[name][seed] = stats
        axes[0, column].set(title=name, xlabel=axis_label(runs))
        add_baselines(axes[1, column], baselines, "average_delay_s")
        axes[1, column].set(xlabel=axis_label(runs))
        for axis in axes[:, column]:
            axis.grid(alpha=0.25)
            if axis.lines:
                axis.legend(fontsize=8)
    axes[0, 0].set_ylabel("Training average delay / s")
    axes[1, 0].set_ylabel("Evaluation average delay / s")
    figure.tight_layout()
    path = output / "convergence.png"
    save_figure(figure, path)
    plt.close(figure)
    return path, convergence


def load_segments(path):
    """读取一个基线或重放汇总，并合并同实验的 checkpoint。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if "policies" in data:
        rows = next(iter(data["policies"].values()))["flight_segments"]
        return data["name"], rows
    checkpoints = data["summaries"]
    rows = []
    for index, source in enumerate(checkpoints[0]["flight_segments"]):
        row = {"start_slot": source["start_slot"]}
        for field, _ in SEGMENT_FIELDS:
            values = np.asarray([
                checkpoint["flight_segments"][index][field] for checkpoint in checkpoints
            ], dtype=float)
            row[field] = float(np.nanmean(values))
        rows.append(row)
    return data["name"], rows


def plot_users(output):
    """从实际用户时隙与到达分母分别绘制二十步分段。"""
    with (output / "users.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["seed"] == "pooled" and r["period"].isdigit()]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    for ax, field, title in zip(axes, ("user_rate", "full_rate", "dag_rate"),
                                ("Covered user slots", "Steps with all 60 covered", "Covered DAG arrivals")):
        for flight in ("grid", "follow"):
            values = [r for r in rows if r["flight"] == flight]
            assert len(values) == 10
            ax.plot([int(r["period"]) for r in values], [100*float(r[field]) for r in values],
                    marker="o", markersize=4, label=flight)
        ax.set(title=title, xlabel="Start slot", ylim=(-2, 102))
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Share (%)")
    axes[0].axhline(80, ls=":", color="0.4")
    axes[0].legend()
    fig.suptitle(f"{rows[0]['scene']} m  /  30 paired episodes  /  20-slot intervals")
    folder = output / "figures/summary"
    save_figure(fig, folder / "users.png")
    plt.close(fig)
    meta = folder / "plot_summary.json"
    data = json.loads(meta.read_text())
    data.update(user_source=str(output / "users.csv"), user_plot=str(folder / "users.png"))
    meta.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_segments(output, paths):
    """绘制多个飞行实验的六项分段统计。"""
    figure, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    markers = ("o", "s", "^", "D", "v", "P", "X", "*")
    linestyles = ("-", "--", "-.", ":", "-", "--", "-.", ":")
    for index, path in enumerate(paths):
        label, rows = load_segments(path)
        slots = np.asarray([row["start_slot"] for row in rows])
        for axis, (field, title) in zip(axes.flat, SEGMENT_FIELDS):
            values = np.asarray([
                np.nan if row[field] is None else row[field] for row in rows
            ])
            axis.plot(
                slots, values, label=label, color=f"C{index}",
                linestyle=linestyles[index], marker=markers[index], markersize=4,
            )
    for axis, (_, title) in zip(axes.flat, SEGMENT_FIELDS):
        axis.set(xlabel="Start slot", ylabel=title)
        axis.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    path = output / "segments.png"
    save_figure(figure, path)
    plt.close(figure)
    return path


def save_matched(output, pairs):
    """逐折扣因子比较联合学习与固定 follow 的放置学习。"""
    figure, axes = plt.subplots(1, len(pairs), figsize=(15, 4.8), squeeze=False)
    for index, (gamma, joint_rows, placement_rows) in enumerate(pairs):
        axis = axes[0, index]
        for rows, label, style in (
            (joint_rows, "Joint learning", "-"),
            (placement_rows, "Fixed follow, placement learning", "--"),
        ):
            if not rows:
                continue
            updates, mean, std = aggregate(rows, "evaluation", "average_delay_s")
            label += f" (n={len(rows)} train seeds)"
            plot_series(axis, updates, mean, std, label, f"C{index}", style)
        axis.set(title=f"gamma={gamma}", xlabel="Update", ylabel="Evaluation delay / s")
        if len(placement_rows) != 3:
            axis.set_title(f"gamma={gamma}\nS2 seed10/11: missing approved source", fontsize=10)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8, loc="upper right")
    figure.tight_layout()
    path = output / "matched_gamma_delay.png"
    save_figure(figure, path)
    plt.close(figure)
    return path


def save_flight(output, paths, train_seed=10, episode=0):
    """用最终重放记录绘制代表回合轨迹和逐时隙实际速度。"""
    trajectory_figure, trajectory_axes = plt.subplots(1, len(paths), figsize=(16, 5.5), squeeze=False)
    speed_figure, speed_axes = plt.subplots(len(paths), 1, figsize=(13, 9), squeeze=False, sharex=True)
    speed_rows, sources = [], []
    for column, path in enumerate(paths):
        data = json.loads(path.read_text(encoding="utf-8"))
        selected = next(row for row in data["summaries"]
                        if f"_seed{train_seed}_checkpoint_0200" in row["checkpoint"])
        run = Path(__file__).resolve().parents[2] / "output/runs" / data["name"]
        with (run / f"seed{train_seed}/metrics.jsonl").open(encoding="utf-8") as stream:
            config = next(json.loads(line) for line in stream if '"configuration"' in line)
        duration = config["environment"]["scheduling"]["slot_duration_s"]
        slot_count = config["environment"]["scheduling"]["arrival_slots"]
        side_length = config["environment"]["region"]["side_length_m"]
        records = []
        with Path(data["raw_records"]).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["checkpoint"] == selected["checkpoint"] and row["episode"] == episode:
                    records.append(row)
                    if len(records) == slot_count:
                        break
        records.sort(key=lambda row: row["slot"])
        if [row["slot"] for row in records] != list(range(slot_count)):
            raise ValueError(f"{data['name']} seed{train_seed} episode{episode} 时隙记录不完整")
        axis = trajectory_axes[0, column]
        speed_axis = speed_axes[column, 0]
        for center in selected["hotspots"]["centers"]:
            axis.add_patch(plt.Circle(center, selected["hotspots"]["radius_m"],
                                      facecolor="tab:orange", edgecolor="tab:orange",
                                      alpha=0.12, linestyle="--"))
            axis.scatter(*center, color="tab:orange", marker="+", s=45)
        for uav in range(config["environment"]["uav"]["count"]):
            before = np.asarray([row["uavs"][uav]["position"] for row in records])
            after = np.asarray([row["uavs"][uav]["position_after"] for row in records])
            positions = np.vstack((before[0], after))
            speeds = np.linalg.norm(after - before, axis=1) / duration
            color = f"C{uav}"
            axis.plot(positions[:, 0], positions[:, 1], color=color, label=f"UAV {uav}", linewidth=1.4)
            axis.scatter(*positions[0], color=color, marker="o", s=40, zorder=3)
            axis.scatter(*positions[-1], color=color, marker="X", s=55, zorder=3)
            for slot in range(0, slot_count, 40):
                axis.annotate("", xy=positions[slot + 1], xytext=positions[slot],
                              arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
            speed_axis.plot([row["slot"] for row in records], speeds, color=color,
                            label=f"UAV {uav}", linewidth=1.0, alpha=0.85)
            speed_rows.extend(dict(experiment=data["name"], train_seed=train_seed,
                                   evaluation_seed=1, episode=episode, slot=row["slot"],
                                   uav=uav, speed_mps=float(speed))
                              for row, speed in zip(records, speeds))
        gamma = config["method"]["gamma"]
        mode = "Joint" if config["method"]["placement"] == "actor" else "Flight actor + per-UAV HEFT"
        axis.set(title=f"{mode}, gamma={gamma}", xlim=(0, side_length), ylim=(0, side_length),
                 xlabel="x / m", ylabel="y / m", aspect="equal")
        axis.grid(alpha=0.2)
        speed_axis.set(title=f"{mode}, gamma={gamma}", ylabel="Speed / (m/s)",
                       xlim=(0, slot_count - 1), ylim=(-0.5, np.sqrt(2) * config["environment"]["uav"]["max_speed"] + 0.5))
        speed_axis.grid(alpha=0.2)
        sources.append(dict(experiment=data["name"], checkpoint=selected["checkpoint"],
                            raw_records=data["raw_records"], config=str(run / f"seed{train_seed}/metrics.jsonl")))
    handles, labels = trajectory_axes[0, 0].get_legend_handles_labels()
    trajectory_figure.legend(handles, labels, loc="lower center", ncol=5)
    trajectory_figure.suptitle(f"Final checkpoint | train seed {train_seed}, eval seed 1, episode {episode}\nCircle: start; X: end; shaded circles: hotspots", fontsize=11)
    trajectory_figure.tight_layout(rect=(0, 0.14, 1, 0.90))
    speed_axes[-1, 0].set_xlabel("Slot (0-based)")
    speed_figure.legend(handles, labels, loc="lower center", ncol=5)
    speed_figure.suptitle(f"Actual displacement / slot duration | train seed {train_seed}, eval seed 1, episode {episode}", fontsize=11)
    speed_figure.tight_layout(rect=(0, 0.05, 1, 0.96))
    figure_paths = [output / "trajectory.png", output / "speed.png"]
    for figure, figure_path in zip((trajectory_figure, speed_figure), figure_paths):
        save_figure(figure, figure_path)
        plt.close(figure)
    with (output / "speed.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(speed_rows[0]))
        writer.writeheader()
        writer.writerows(speed_rows)
    (output / "flight_plot.json").write_text(json.dumps(dict(
        sources=sources, train_seed=train_seed, evaluation_seed=1, episode=episode,
        speed_definition="horizontal actual displacement / saved slot_duration_s; no smoothing",
        figures=[str(p) for p in figure_paths],
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    return figure_paths


def save_health_variants(output, runs, health):
    """按显式选择生成任务量版、能耗版或两种健康图。"""
    variants = ("tasks", "energy") if health == "both" else (health,)
    return [save_health(output, runs, flight_energy=variant == "energy") for variant in variants]


def save_sample(run, seed, output, seed_rows, health="both"):
    """预览筛选后的一个种子，使用真实配置拆分奖励并注明数据范围。"""
    kinds = seed_rows[f"seed{seed}"]
    meta = kinds["_meta"]
    method, environment = meta["method"], meta["environment"]
    train, evaluation = kinds["train"], kinds["evaluation"]
    mode = method.get("reward_mode", "delay")
    title = f"{run.name} | reward={mode} | gamma={method['gamma']} | seed{seed}"
    runs = [(run.name, seed_rows)]
    xlabel = axis_label(runs)
    note = (f"One training seed; no seed uncertainty band. Deterministic evaluation: "
            f"seed {method['evaluation_seed']}, {method['evaluation_episodes']} episodes.")
    if meta["online"]:
        schedule = (f"Online: {method['num_envs']} environments; update every {method['update_every']} rounds; "
                    f"evaluation every {method['eval_every']} cycles")
    else:
        schedule = (f"Training: {method['episodes_per_update']} episodes/update; "
                    f"evaluation every {method['evaluation_interval']} updates")
    paths = []

    def finish(figure, filename, subtitle):
        figure.suptitle(title, fontsize=12, fontweight="bold", y=0.985)
        figure.text(0.5, 0.92, subtitle, ha="center", fontsize=9, color="0.35")
        figure.text(0.5, 0.015, note, ha="center", fontsize=9, color="0.35")
        figure.tight_layout(rect=(0.015, 0.045, 0.985, 0.89))
        path = output / filename
        save_figure(figure, path)
        plt.close(figure)
        paths.append(str(path))

    def panel(axis, records, field, heading, unit, color, scale=1.0, smooth=False):
        axis.set(title=heading, xlabel=xlabel, ylabel=unit)
        selected = [row for row in records if field in row]
        if not selected:
            mark_missing(axis)
            return
        x = np.asarray([row["_x"] for row in selected])
        values = np.asarray([row[field] for row in selected]) * scale
        axis.plot(x, values, color=color, alpha=0.3 if smooth else 1.0,
                  linewidth=0.9 if smooth else 1.8, label="Raw",
                  marker="o" if not smooth or len(x) == 1 else None, markersize=3)
        if smooth:
            window = min(5, len(values))
            axis.plot(x[window - 1:], moving_average(values, window), color=color,
                      linewidth=2, label=f"{window}-point mean")
            axis.legend(fontsize=8)
        axis.text(0.97, 0.96, f"{xlabel} {x[-1]:g}: {values[-1]:.3f}",
                  transform=axis.transAxes, ha="right", va="top", fontsize=9,
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
        axis.grid(alpha=0.2)
        axis.margins(y=0.2)

    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    panel(axes[0, 0], train, "episode_return", "A  Training return (higher is better)",
          "Mean return / episode", "#0072B2", smooth=True)
    panel(axes[0, 1], evaluation, "average_delay_s", "B  Evaluation delay (lower is better)",
          "Delay / s", "#D55E00")
    panel(axes[1, 0], evaluation, "on_time_rate", "C  On-time DAG rate (higher is better)",
          "On-time rate / %", "#009E73", scale=100)
    panel(axes[1, 1], evaluation, "flight_energy_j", "D  Flight energy (lower is better)",
          "Team flight energy / (kJ / episode)", "#CC79A7", scale=0.001)
    finish(figure, "performance.png", schedule)

    figure, axes = plt.subplots(2, 3, figsize=(14, 8))
    max_error = None
    deadline = environment["scheduling"]["deadline_s"]
    for row_index, (records, subset) in enumerate(((train, "Training"), (evaluation, "Evaluation"))):
        components = []
        for row in records:
            required = ("total_delay_s", "episode_return") + (("flight_energy_j",) if mode == "energy" else ())
            if not all(field in row for field in required):
                continue
            count = method["delay_count"] if mode == "energy" else method["expected_arrivals"]
            delay = -row["total_delay_s"] / row["_episodes"] / (count * deadline)
            flight = 0.0
            if mode == "energy":
                delay *= 0.5
                flight = -0.5 * row["flight_energy_j"] / method["flight_energy_ref"]
            error = abs(delay + flight - row["episode_return"])
            max_error = max(max_error or 0.0, error)
            if error > 1e-7:
                raise ValueError(f"奖励拆分与真实回报不一致：{error}")
            components.append(dict(row, delay_term=delay, flight_term=flight))
        for column, (field, label, color) in enumerate((
            ("episode_return", "Total return", "C0"),
            ("delay_term", "Delay term", "C1"),
            ("flight_term", "Flight term" if mode == "energy" else "Flight term (not in reward)", "C2"),
        )):
            panel(axes[row_index, column], components, field, f"{subset}: {label}",
                  "Reward / episode", color, smooth=row_index == 0)
    finish(figure, "reward_components.png",
           "Independent y-axis ranges; components use saved reward parameters and actual episode counts.")
    paths.extend(str(path) for path in save_health_variants(output, runs, health))
    return dict(source=str(run), seed=seed, training_points=len(train), evaluations=len(evaluation),
                reward_component_max_error=max_error,
                final_evaluation=evaluation[-1] if evaluation else None, figures=paths)


def main():
    """按显式来源、进度和健康图口径绘图，所有产物直接写入指定目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, nargs="+")
    parser.add_argument("--baselines", type=Path)
    parser.add_argument("--references", type=Path, nargs="+")
    parser.add_argument("--segments", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True, help="图片和plot_summary.json的直接输出目录")
    parser.add_argument("--training", action="store_true", help="只绘制单种子训练健康和回报")
    parser.add_argument("--sample", action="store_true", help="单种子性能、奖励拆分及健康图")
    parser.add_argument("--seed", type=int, help="普通模式省略时读取全部种子；sample省略时用10")
    parser.add_argument("--max-update", type=int, help="按原始更新号筛选，普通和sample模式均生效")
    parser.add_argument("--x-axis", choices=("auto", "update", "env_steps"), default="auto",
                        help="auto：在线或混合流程用环境步，旧流程用更新号")
    parser.add_argument("--max-env-steps", type=int, help="两种模式共同的采样预算上限，包含在线prefill")
    parser.add_argument("--health", choices=("tasks", "energy", "both"), default="both")
    parser.add_argument("--reward-compare", action="store_true", help="两个--run的评估三联图，差值为第二组减第一组")
    options = parser.parse_args()
    if options.sample and (not options.run or len(options.run) != 1):
        parser.error("--sample需要一个--run来源")
    if options.reward_compare and (not options.run or len(options.run) != 2 or options.sample):
        parser.error("--reward-compare需要恰好两个--run来源，不能与--sample同时使用")
    if not options.run and not options.segments:
        parser.error("需要--run或--segments")
    seed = 10 if options.sample and options.seed is None else options.seed
    runs = [(path.name, load_seed_rows(path, seed, options.max_update)) for path in options.run or []]
    if any(not seeds or any("_meta" not in kinds for kinds in seeds.values()) for _, seeds in runs):
        parser.error("--run需要训练日志；请检查路径和种子，规则基线请使用--baselines或--references")
    alignment = prepare_runs(runs, options.x_axis, options.max_env_steps) if runs else {}
    options.output.mkdir(parents=True, exist_ok=True)
    figures, convergence, sample = [], {}, {}
    if options.training:
        if len(runs) != 1 or seed is None:
            parser.error("--training 需要一组实验和单个种子")
        figures.extend(save_health_variants(options.output, runs, options.health))
        figures.append(save_return(options.output, runs[0][1]))
    elif options.sample:
        sample = save_sample(options.run[0], seed, options.output, runs[0][1], options.health)
        figures.extend(Path(path) for path in sample["figures"])
    elif runs:
        reference_paths = ([options.baselines / "summary.json"] if options.baselines else [])
        reference_paths += options.references or []
        baselines = load_references(reference_paths)
        figures.extend([
            save_evaluation(options.output, runs, baselines, "average_delay_s",
                            "Evaluation average delay / s", "evaluation_delay.png"),
            save_evaluation(options.output, runs, baselines, "on_time_rate",
                            "Evaluation on-time rate", "evaluation_on_time.png"),
            save_coverage(options.output, runs, baselines),
        ])
        figures.extend(save_health_variants(options.output, runs, options.health))
        if not all(k["_meta"]["method"].get("reward_mode") == "v1" for _, seeds in runs for k in seeds.values()):
            figures.extend(save_short_run(options.output, runs))
        convergence_path, convergence = save_convergence(options.output, runs, baselines)
        figures.append(convergence_path)
        if options.reward_compare:
            figures.append(save_reward(options.output, runs))
    if options.segments:
        figures.append(save_segments(options.output, options.segments))
    sources = {}
    for name, seeds in runs:
        sources[name] = {}
        for seed_name, kinds in seeds.items():
            sources[name][seed_name] = dict(kinds["_meta"], counts={
                kind: len(kinds[kind]) for kind in ("update", "train", "evaluation")},
                last_update=max((row["update"] for row in kinds["update"]), default=None),
                last_env_steps=max((row["env_steps"] for row in kinds["update"]), default=None))
    summary = dict(runs=[str(path) for path in options.run or []], seed=seed,
                   max_update=options.max_update, alignment=alignment, health=options.health,
                   sources=sources, figures=[str(path) for path in figures], convergence=convergence,
                   sample=sample, baselines=str(options.baselines) if options.baselines else None,
                   references=[str(path) for path in options.references or []],
                   segments=[str(path) for path in options.segments or []])
    (options.output / "plot_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for path in figures:
        print(path)


if __name__ == "__main__":
    main()
