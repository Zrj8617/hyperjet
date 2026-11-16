"""把多个正式实验的评估曲线和训练健康度画在同一组图中。"""

import argparse
import json
from pathlib import Path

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


def load_seed_rows(run):
    """按 seed 读取新格式 metrics.jsonl。"""
    rows = {}
    for seed in sorted(run.glob("seed*")):
        kinds = {}
        with (seed / "metrics.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                kinds.setdefault(row["kind"], []).append(row)
        rows[seed.name] = kinds
    return rows


def aggregate(seed_rows, kind, field):
    """按更新编号聚合多种子的标量字段。"""
    updates = sorted({row["update"] for kinds in seed_rows.values() for row in kinds[kind]})
    values = np.asarray([[next(row[field] for row in kinds[kind] if row["update"] == update)
                          for update in updates] for kinds in seed_rows.values()])
    return np.asarray(updates), values.mean(axis=0), values.std(axis=0)


def plot_series(axis, updates, mean, std, label, color, linestyle="-"):
    """单种子画线，多种子增加均值标准差阴影。"""
    axis.plot(updates, mean, label=label, color=color, linestyle=linestyle)
    if np.any(std):
        axis.fill_between(updates, mean - std, mean + std, alpha=0.16, color=color)


def add_baselines(axis, summaries, field):
    """增加四个固定评估基线的水平线。"""
    for name, values in summaries.items():
        axis.axhline(values[field], linestyle=":", linewidth=1.1,
                     color=BASELINE_COLORS.get(values["policy"], "tab:purple"), label=name)


def save_evaluation(output, runs, baselines, field, ylabel, filename):
    """绘制多个方案的一个评估主指标及基线。"""
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    for index, (name, rows) in enumerate(runs):
        updates, mean, std = aggregate(rows, "evaluation", field)
        plot_series(axis, updates, mean, std, name, f"C{index}")
    add_baselines(axis, baselines, field)
    axis.set(xlabel="Update", ylabel=ylabel)
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    figure.tight_layout()
    path = output / "figures" / filename
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def save_coverage(output, runs, baselines):
    """并排绘制覆盖占比与覆盖内完成率。"""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for axis, field, title in zip(
        axes, ("covered_share", "covered_on_time_rate"),
        ("Covered DAG share", "Covered DAG on-time rate"),
    ):
        for index, (name, rows) in enumerate(runs):
            updates, mean, std = aggregate(rows, "evaluation", field)
            plot_series(axis, updates, mean, std, name, f"C{index}")
        add_baselines(axis, baselines, field)
        axis.set(xlabel="Update", ylabel=title)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7)
    figure.tight_layout()
    path = output / "figures/evaluation_coverage.png"
    figure.savefig(path, dpi=150)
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
            row["update"]: row[field]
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


def plot_health_field(axis, runs, fields, title):
    """绘制旧单 actor 或联合模式的一个健康度指标。"""
    for index, (name, rows) in enumerate(runs):
        for field, suffix, linestyle in fields:
            result = aggregate_available(rows, "update", field)
            if result is None:
                continue
            updates, mean, std = result
            label = name if not suffix else f"{name} {suffix}"
            plot_series(axis, updates, mean, std, label, f"C{index}", linestyle)
    axis.set(xlabel="Update", ylabel=title)
    axis.grid(alpha=0.25)
    if axis.lines:
        axis.legend(fontsize=7)


def save_health(output, runs):
    """分别绘制两个 actor 的 PPO 健康度，并兼容旧单 actor 日志。"""
    figure, axes = plt.subplots(3, 3, figsize=(14, 10))
    plot_health_field(axes[0, 0], runs, (("value_loss", "", "-"),), "Value loss")
    plot_health_field(
        axes[0, 1], runs,
        (("flight_entropy", "flight", "-"),
         ("placement_entropy", "placement", "--"),
         ("entropy", "", "-")),
        "Actor entropy",
    )
    plot_health_field(
        axes[0, 2], runs,
        (("flight_approx_kl", "flight", "-"),
         ("placement_approx_kl", "placement", "--"),
         ("approx_kl", "", "-")),
        "Approximate KL",
    )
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
        axes[2, 1], runs, (("placement_tasks", "", "-"),),
        "Placement tasks per update",
    )

    for index, (name, rows) in enumerate(runs):
        seed_series = []
        for kinds in rows.values():
            values_by_update = {}
            for row in kinds.get("update", []):
                if "flight_log_std" in row:
                    values_by_update[row["update"]] = np.asarray(
                        row["flight_log_std"], dtype=float,
                    ).mean(axis=0)
            if values_by_update:
                seed_series.append(values_by_update)
        if seed_series:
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

    for index, (name, rows) in enumerate(runs):
        result = aggregate_available(rows, "update", "episode_return")
        if result is None:
            continue
        updates, _, _ = result
        window = min(5, len(updates))
        seed_returns = np.asarray([
            [next(row["episode_return"] for row in kinds["update"]
                  if row["update"] == update)
             for update in updates]
            for kinds in rows.values()
        ])
        seed_smoothed = np.asarray([
            moving_average(values, window) for values in seed_returns
        ])
        plot_series(
            axes[2, 2], updates[window - 1:],
            seed_smoothed.mean(axis=0), seed_smoothed.std(axis=0),
            name, f"C{index}",
        )

    axes[1, 2].set(xlabel="Update", ylabel="Mean flight log_std")
    if not axes[1, 2].lines:
        axes[1, 2].text(
            0.5, 0.5, "Fixed follow flight\\nlog_std: not applicable",
            ha="center", va="center", transform=axes[1, 2].transAxes,
        )
    axes[2, 2].set(xlabel="Update", ylabel="Training return moving average")
    for axis in (axes[1, 2], axes[2, 2]):
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend(fontsize=7)
    figure.tight_layout()
    path = output / "figures/training_health.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def save_short_run(output, runs):
    """绘制短跑检查的性能、耗时与内存，不作收敛判断。"""
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    panels = (
        (axes[0, 0], (("average_delay_s", "Delay", "-", "o"),),
         "Training average delay / s"),
        (axes[0, 1], (("on_time_rate", "On-time rate", "-", "o"),
                      ("covered_share", "Covered share", "--", "s")), "Share"),
        (axes[1, 0], (("elapsed_s", "Total", "-", "o"),
                      ("sampling_s", "Sampling", "--", "s"),
                      ("update_s", "PPO update", ":", "^")), "Time per update / s"),
    )
    for axis, fields, ylabel in panels:
        for run_index, (name, rows) in enumerate(runs):
            for field, label, linestyle, marker in fields:
                result = aggregate_available(rows, "update", field)
                if result is None:
                    continue
                updates, mean, _ = result
                axis.plot(updates, mean, color=f"C{run_index}", linestyle=linestyle,
                          marker=marker, markersize=4, linewidth=1.5,
                          label=label if len(runs) == 1 else f"{name} {label}")
        axis.set(xlabel="Update", ylabel=ylabel)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)

    memory_axis = axes[1, 1]
    for run_index, (name, rows) in enumerate(runs):
        for field, label, linestyle, marker in (
            ("training_peak_rss_mb", "Training process", "-", "o"),
            ("workers_peak_rss_mb_sum", "32 rollout workers", "--", "s"),
        ):
            result = aggregate_available(rows, "update", field)
            if result is None:
                continue
            updates, mean, _ = result
            memory_axis.plot(updates, mean / 1024.0, color=f"C{run_index}",
                             linestyle=linestyle, marker=marker, markersize=4,
                             linewidth=1.5,
                             label=label if len(runs) == 1 else f"{name} {label}")
    memory_axis.set(xlabel="Update", ylabel="Peak process memory / GiB")
    memory_axis.grid(alpha=0.25)
    memory_axis.legend(fontsize=8)
    figure.tight_layout()
    png_path = output / "figures/short_run_summary.png"
    pdf_path = output / "figures/short_run_summary.pdf"
    figure.savefig(png_path, dpi=180)
    figure.savefig(pdf_path)
    plt.close(figure)
    return png_path, pdf_path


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
    """分开绘制训练与评估时延，并汇总末段收敛数字。"""
    figure, axes = plt.subplots(
        2, len(runs), figsize=(5.2 * len(runs), 8), sharey="row", squeeze=False,
    )
    convergence = {}
    header_printed = False
    for column, (name, seed_rows) in enumerate(runs):
        convergence[name] = {}
        for index, (seed, kinds) in enumerate(seed_rows.items()):
            color = f"C{index}"
            train_updates = np.asarray([row["update"] for row in kinds["update"]])
            train_delays = np.asarray([row["average_delay_s"] for row in kinds["update"]])
            axes[0, column].plot(
                train_updates, train_delays, color=color, linewidth=0.8, alpha=0.3,
            )
            window = min(5, len(train_updates))
            smooth = moving_average(train_delays, window)
            axes[0, column].plot(
                train_updates[window - 1:], smooth, color=color, linewidth=2, label=seed,
            )

            evaluation = kinds["evaluation"]
            eval_updates = np.asarray([row["update"] for row in evaluation])
            eval_delays = np.asarray([row["average_delay_s"] for row in evaluation])
            axes[1, column].plot(
                eval_updates, eval_delays, color=color, marker="o", markersize=4, label=seed,
            )

            slope = (
                float(np.polyfit(train_updates[-20:], train_delays[-20:], 1)[0] * 10)
                if len(train_updates) >= 200 else None
            )
            eval_values = {
                row["update"]: float(row["average_delay_s"])
                for row in evaluation[-3:]
            }
            if not header_printed:
                print(
                    "experiment\tseed\tslope_s_per_10_updates\t"
                    + "\t".join(f"eval_{update}_s" for update in eval_values)
                )
                header_printed = True
            convergence[name][seed] = {
                "slope_s_per_10_updates": slope,
                "slope_status": "available" if slope is not None else "insufficient_updates",
                "evaluation_delay_s": {str(update): value for update, value in eval_values.items()},
            }
            segments = []
            if len(train_updates) >= 200:
                for first in range(1, int(train_updates.max()) + 1, 10):
                    selected = (train_updates >= first) & (train_updates < first + 10)
                    if selected.sum() != 10:
                        continue
                    values = train_delays[selected]
                    segments.append(dict(start_update=first, end_update=first + 9,
                                         values_s=values.tolist(), mean_s=float(values.mean()),
                                         std_s=float(values.std(ddof=0))))
            convergence[name][seed]["segments"] = segments
            if len(segments) >= 2:
                convergence[name][seed].update(
                    last_two_difference_s=segments[-1]["mean_s"] - segments[-2]["mean_s"],
                    last_segment_std_s=segments[-1]["std_s"],
                )
            print(json.dumps(dict(experiment=name, seed=seed, **convergence[name][seed])))
            slope_text = f"{slope:.9f}" if slope is not None else "insufficient_updates"
            print(
                f"{name}\\t{seed}\\t{slope_text}\\t"
                + "\\t".join(f"{value:.9f}" for value in eval_values.values())
            )

        axes[0, column].set(title=name, xlabel="Update")
        axes[0, column].grid(alpha=0.25)
        axes[0, column].legend(fontsize=8)
        add_baselines(axes[1, column], baselines, "average_delay_s")
        axes[1, column].set(xlabel="Update")
        axes[1, column].grid(alpha=0.25)
        axes[1, column].legend(fontsize=7)
    axes[0, 0].set_ylabel("Training average delay / s")
    axes[1, 0].set_ylabel("Evaluation average delay / s")
    figure.tight_layout()
    path = output / "figures/convergence.png"
    figure.savefig(path, dpi=150)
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
    path = output / "figures/segments.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def main():
    """读取正式实验，绘制学习曲线或飞行分段对比。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, nargs="+")
    parser.add_argument("--baselines", type=Path)
    parser.add_argument("--references", type=Path, nargs="+")
    parser.add_argument("--segments", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    figures = []
    convergence = {}
    if options.run:
        (options.output / "figures").mkdir(exist_ok=True)
        runs = [(path.name, load_seed_rows(path)) for path in options.run]
        reference_paths = ([options.baselines / "summary.json"] if options.baselines else [])
        reference_paths += options.references or []
        baselines = load_references(reference_paths)
        figures.extend([
            save_evaluation(options.output, runs, baselines, "average_delay_s",
                            "Evaluation average delay / s", "evaluation_delay.png"),
            save_evaluation(options.output, runs, baselines, "on_time_rate",
                            "Evaluation on-time rate", "evaluation_on_time.png"),
            save_coverage(options.output, runs, baselines),
            save_health(options.output, runs),
        ])
        figures.extend(save_short_run(options.output, runs))
        convergence_path, convergence = save_convergence(
            options.output, runs, baselines,
        )
        figures.append(convergence_path)
    if options.segments:
        (options.output / "figures").mkdir(exist_ok=True)
        figures.append(save_segments(options.output, options.segments))
    (options.output / "summary.json").write_text(json.dumps({
        "runs": [str(path) for path in options.run] if options.run else [],
        "baselines": str(options.baselines) if options.baselines else None,
        "references": [str(path) for path in options.references or []],
        "segments": [str(path) for path in options.segments] if options.segments else [],
        "figures": [str(path) for path in figures],
        "convergence": convergence,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for path in figures:
        print(path)


if __name__ == "__main__":
    main()
