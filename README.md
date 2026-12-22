# HyperUAV 改派版 MAPPO · 1222b / 1222c

这是 2026-12-22 四组正式实验的源码快照。训练入口是 [online.py](experiments_v2/runs/online.py)，配置见 [config](config)，后续评估频率和断点接续由 [switch.py](experiments_v2/runs/queue/eval_1222_2055/switch.py) 控制。仓库只包含代码和设置，训练数据、运行状态、模型和回放池留在实验服务器。

## 四组设置

每组独立运行 seed 10、11、12。地图边长 800 m，无人机与用户发射功率均为 0.1 W，接收门限 −80 dBm。每局 200 步，使用双头 Actor、MLP Critic、Reward V1，折扣系数 0.99。

| 组别 | 编码 | 卸载损失平均方式 | `--observation-mode` | `--placement-average` |
|---|---|---|---|---|
| A | raw | 按动作 | raw | action |
| B | raw | 按有任务的机步 | raw | owner |
| C | 共享 MLP | 按动作 | train | action |
| D | 共享 MLP | 按有任务的机步 | train | owner |

训练环境为 Linux、Python 3.12.13、PyTorch 2.2.0+cu118、NumPy 1.26.4、Matplotlib 3.10.6。训练和优化器常驻 GPU，5 个 CPU 环境使用独立采样副本。实时读取由 [tracking.py](experiments_v2/runs/tracking.py) 在单独的 TensorBoard 和 Aim 环境中完成。

## 训练与评估

每路预采 2,000 步，磁盘回放池容量为 1,000,000 步。每批新增 5 步，抽 5 段各 128 步，做 5 轮 PPO，每轮 1 个 minibatch。训练环境步数等于 2,000 加累计更新批数的 5 倍。每 4,000 批保存完整断点。

- **1222b** 共 64,000 批，累计 322,000 步。起初每 2,000 批评估一次。切换断点本身保留原评估，之后每 200 批即 1,000 步评估一次。每次固定 seed 1 的第 0～9 局。
- **1222c** 从各路第 64,000 批断点继续 16,000 批，目标为累计 402,000 步。沿用每 200 批评估，逐步日志使用无损压缩的 `steps.jsonl.gz`，标量日志仍是 `metrics.jsonl`。

下表是各路实际切换评估频率的批次。组图由 [plot.py](experiments_v2/runs/plot.py) 按种子共同具备的环境步聚合，不补跑早期缺失点。

| 组别 | seed 10 | seed 11 | seed 12 |
|---|---:|---:|---:|
| A | 16,000 | 16,000 | 20,000 |
| B | 16,000 | 20,000 | 20,000 |
| C | 16,000 | 16,000 | 16,000 |
| D | 16,000 | 16,000 | 12,000 |

## 单路运行示例

以下命令从仓库根目录启动一条独立的 A10，演示当前每 1,000 步评估的设置。要重现历史评估节奏，先将 `--eval-every` 设为 2000，在表中指定批次的完整断点处切换，再以 `--resume` 接续到新目录，`--total-cycles` 填 64000 减去断点批数。

```bash
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=0 python -B -u experiments_v2/runs/online.py \
  --output output/runs/example-A10 --seed 10 --device cuda --reward-mode v1 \
  --observation-mode raw --placement-average action --num-envs 5 --initial-episodes 2 \
  --buffer-capacity 1000000 --batch-size 5 --sequence-length 128 --ppo-epochs 5 \
  --num-mini-batch 1 --total-cycles 64000 --eval-every 200 --checkpoint-every 4000 \
  --evaluation-seed 1 --evaluation-episodes 10
```

## 服务端控制流程

[dispatch.py](experiments_v2/runs/dispatch.py) 是首发入口，保留最初的 2,000 批间隔。[queue](experiments_v2/runs/queue) 保留 NumPy 运行环境切换、续训排队、评估提频和归并逻辑。控制脚本针对当次部署的 PID、已有目录和状态文件，会向匹配的原进程发送停止信号，仅供复核当次交接流程。新实验使用上面的训练入口。

实际部署中，三个控制器子目录与执行副本 `env/` 并列，位于 `output/checks/dispatch_1222_1639/` 下。续训还需要原配置、两份日志以及断点指向的回放池。已封口轨迹通过硬链接共享。公开副本将两处看板 Python 绝对路径改为环境变量 `HYPERUAV_VIEW_PYTHON`，未指定时使用当前 Python。
