# 双 Actor 折扣因子对比与接力调度执行提示词（2026-11-15）

> 给负责服务器执行的窗口。当前任务是启动三组正式训练和五轮自动接力，不重新设计算法，不推进 S3。用户要求程序稳定挂起后即可返回 PID 与预计完成时间，不需要当前窗口等待全部训练结束。

## 目标

使用当前已经通过 10-update 正式规模检查的双 Actor 版本，对共同折扣因子 `gamma=0.99 / 0.8 / 0.5` 做三组对比。每组使用 seed 10、11、12，各训练 200 updates，共九个训练任务。最多同时运行两个正式训练；按五轮启动，每轮全部结束后自动进入下一轮。

唯一实验因素是共同折扣因子。三个方案均为：

- `flight=actor`
- `placement=actor`
- `flight_actor=shared`
- `user_info=full`
- `episodes_per_update=32`
- `rollout_workers=32`
- 每个 episode 200 时隙
- PPO 15 轮、1 个 minibatch
- 两个 Actor 使用同一个本组 gamma；GAE lambda、学习率、熵系数、奖励、观测、环境和其他参数保持当前配置不变

实验名按实际启动日固定为 `joint-gamma99_<月日>`、`joint-gamma80_<月日>`、`joint-gamma50_<月日>`。如果在 11 月 15 日启动，就是：

- `joint-gamma99_1115`
- `joint-gamma80_1115`
- `joint-gamma50_1115`

## 1. 开始前只做必要核对

- [ ] 先读本地 `D:\CodeFile\HyperUAV-zdq\AGENTS.md`、`hyperuav-new-route-status.md` 的“已定方案”和“下一步”，以及本提示词。需求只按需看 §0.5.8、§0.5.11。
- [ ] 本地编辑源只能是 `D:\CodeFile\HyperUAV-zdq`，服务器执行副本只能是 `/data2/zrj2025/HyperUAV-zdq`，不要混用其他 HyperUAV 仓库。
- [ ] 记录本地和服务器的实际分支、HEAD、dirty 文件；确认服务器仍包含当前双 Actor 和训练性能修复。使用文本 diff 核对必要代码，不做哈希，不 reset，不覆盖无关未提交改动。
- [ ] 记录服务器可用内存、CPU、磁盘和现有训练进程。之前单任务 10-update 检查的主进程峰值约 1.90 GiB、32 workers 峰值合计约 13.96 GiB；双并发按约 32 GiB 量级评估。若当前资源不足以安全运行两个任务，停止启动并报告实测资源，不自行降低 episodes、workers、PPO 轮数或 minibatch。
- [ ] 核对三个目标实验目录均不存在。不得覆盖旧正式结果；如果同名目录已经存在，先报告内容和状态，不自动删除，也不自行决定 b/c 后缀。
- [ ] 不重复跑已经通过的 2-update smoke 和 10-update 容量检查。若代码自上次检查后发生了会影响双 Actor 训练的改动，先说明具体 diff，再只重跑受影响的必要检查。

当前仍有一项证据边界：完整 `checks/joint.py --reference-root ...` 尚未完成，旧模式动作/随机序列回归等仍是待验证项。对此如实记录，不伪造成已经通过；但用户本次已明确决定启动这九个正式训练，不因此擅自改实验参数。

## 2. 五轮顺序

固定采用下面顺序，确保同一轮的两个任务不写同一个实验根目录：

1. `gamma=0.99 seed10` + `gamma=0.8 seed10`
2. `gamma=0.5 seed10` + `gamma=0.99 seed11`
3. `gamma=0.8 seed11` + `gamma=0.5 seed11`
4. `gamma=0.99 seed12` + `gamma=0.8 seed12`
5. `gamma=0.5 seed12`

每轮用子进程退出状态判断完成，不用固定 `sleep 4h` 盲启动。任一任务异常退出时：等待同轮另一个任务自然结束，记录两个退出码，然后停止后续轮次；不要自动重跑、续训或改参数。正常时立即进入下一轮。

## 3. 在服务器创建一次性接力程序

接力程序是服务器运行产物，不新增仓库训练入口。放在 `output/runs/`，与总日志和 PID 文件一起保留。将下面脚本中的 Python 路径先按服务器实际环境核对；此前使用的是 `/data2/zrj2025/.conda/envs/uav322/bin/python`。

```bash
cd /data2/zrj2025/HyperUAV-zdq

run_day=$(TZ=Asia/Shanghai date +%m%d)
relay="output/runs/joint-discount_${run_day}-relay.sh"

cat > "$relay" <<'BASH'
#!/usr/bin/env bash
set -u
set -o pipefail

REPO=/data2/zrj2025/HyperUAV-zdq
PYTHON=/data2/zrj2025/.conda/envs/uav322/bin/python
RUN_DAY=$(TZ=Asia/Shanghai date +%m%d)
STATUS="$REPO/output/runs/joint-discount_${RUN_DAY}-relay.status.log"

cd "$REPO" || exit 1

name_for() {
    case "$1" in
        0.99) printf 'joint-gamma99_%s' "$RUN_DAY" ;;
        0.8)  printf 'joint-gamma80_%s' "$RUN_DAY" ;;
        0.5)  printf 'joint-gamma50_%s' "$RUN_DAY" ;;
    esac
}

log_status() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" >> "$STATUS"
}

run_job() {
    gamma=$1
    seed=$2
    name=$(name_for "$gamma")
    seed_dir="$REPO/output/runs/$name/seed$seed"
    mkdir -p "$seed_dir"
    log_status "START name=$name gamma=$gamma seed=$seed"
    "$PYTHON" experiments_v2/runs/train.py train \
        --name "$name" \
        --seed "$seed" \
        --flight actor \
        --placement actor \
        --flight-actor shared \
        --user-info full \
        --gamma "$gamma" \
        --updates 200 \
        --episodes-per-update 32 \
        --rollout-workers 32 \
        > "$seed_dir/stdout.log" 2>&1
    code=$?
    log_status "END name=$name gamma=$gamma seed=$seed exit=$code"
    return "$code"
}

run_pair() {
    round=$1
    gamma_a=$2
    seed_a=$3
    gamma_b=$4
    seed_b=$5
    log_status "ROUND_START round=$round"
    run_job "$gamma_a" "$seed_a" &
    pid_a=$!
    run_job "$gamma_b" "$seed_b" &
    pid_b=$!
    log_status "ROUND_PIDS round=$round pid_a=$pid_a pid_b=$pid_b"
    wait "$pid_a"
    code_a=$?
    wait "$pid_b"
    code_b=$?
    log_status "ROUND_END round=$round exit_a=$code_a exit_b=$code_b"
    if [ "$code_a" -ne 0 ] || [ "$code_b" -ne 0 ]; then
        log_status "RELAY_STOP failed_round=$round"
        return 1
    fi
}

: > "$STATUS"
log_status "RELAY_START"

run_pair 1 0.99 10 0.8 10 || exit 1
run_pair 2 0.5 10 0.99 11 || exit 1
run_pair 3 0.8 11 0.5 11 || exit 1
run_pair 4 0.99 12 0.8 12 || exit 1

log_status "ROUND_START round=5"
run_job 0.5 12
code=$?
log_status "ROUND_END round=5 exit=$code"
if [ "$code" -ne 0 ]; then
    log_status "RELAY_STOP failed_round=5"
    exit "$code"
fi

log_status "RELAY_DONE"
BASH

chmod +x "$relay"
```

创建脚本后先做静态检查并打印最终内容，不运行训练来测试脚本：

```bash
bash -n "$relay"
sed -n '1,240p' "$relay"
```

确认 `run_day`、Python 路径、五轮顺序、九个任务和每条训练命令正确后，再后台启动：

```bash
relay_log="output/runs/joint-discount_${run_day}-relay.log"
relay_pid="output/runs/joint-discount_${run_day}-relay.pid"
nohup bash "$relay" > "$relay_log" 2>&1 &
echo $! > "$relay_pid"
```

不要启动第二份调度器。不要用 `killall`、`pkill python` 等宽泛命令处理进程。

## 4. 启动后的最低确认与返回

- [ ] 读取 PID 文件，确认接力主进程存在。
- [ ] 确认第1轮只有 `joint-gamma99_<月日>/seed10` 和 `joint-gamma80_<月日>/seed10` 两个正式训练主进程；其余七个尚未提前启动。32 个 rollout workers 是各训练的采样子进程，不把它们误报为额外正式训练。
- [ ] 确认两个 `metrics.jsonl` 已写入 `kind="configuration"`，实际为双 Actor、gamma 分别为 0.99/0.8、32 episodes/update、32 workers、两个 actor optimizer 和一个 critic optimizer。
- [ ] 检查启动阶段没有 OOM、Traceback 或参数解析错误。程序稳定挂起后即可结束当前执行窗口，不等待200次训练完成，不持续轮询。

按 10-update 单任务实测 `58.36 s/update`，一个 seed 无并发减速约 `3小时14分`，五轮理论约 `16.2小时`。双并发会有资源竞争，启动时先给用户 `18–24小时` 的预计总完成时间；若第1轮很快获得更可信的每 update 用时，可据实更新，但不要承诺精确到分钟。

启动后请返回：

1. 本地/服务器分支、HEAD、dirty 文件和是否存在影响双 Actor 的新 diff。
2. 三个正式实验名、九条任务矩阵和五轮顺序。
3. 接力 PID、两条首轮训练 PID、接力脚本、总日志、状态日志、两个 seed10 stdout 和 metrics 路径。
4. 首轮两个配置记录的关键字段，以及当前内存、CPU、磁盘情况。
5. 实际启动时间和预计完成时间，明确这是“已启动”，不是“已完成”。

训练完成后先保留原始结果。不要自动改 Excel、需求或状态文档，不自动调参，不自动启动 S3，也不因为某组结果不好而挑 checkpoint。后续重放、绘图、跨种子统计和登记由用户带回完成状态后另行安排。
