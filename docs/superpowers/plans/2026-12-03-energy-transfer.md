# 给师弟GPT：在独立服务器运行四组新奖励实验

这份说明可整份发给师弟的GPT执行。用户已授权在师弟服务器的`ssd-data3`下拉取代码、新建专用Python环境、安装必要依赖、验收并启动下列四组训练。**最多两路并发，有空位后接下一组；挂上并确认健康后停止窗口监控，后台训练和正常绘图、打包继续。** 不需要等待发送方服务器上的观测MLP九组，不连接或修改发送方服务器。

本说明是既定方案的执行入口，不是新需求。研究设置仍以仓库唯一需求§0.5.11第5条为准；本说明中明确的独立服务器路径、两路并发、固定回传名称覆盖旧计划中的我方路径、四路并发和前置等待。不要直接执行旧`2026-12-02-energy.md`的九路接力流程。

## 1. 拉取哪份代码

- GitHub仓库：<https://github.com/Zrj8617/hyperjet>
- 分支：`param-realign-20260914`。
- 拉取本说明所在版本；启动前记录真实分支、完整commit和dirty文件，具体提交也以发送方交付消息中的链接为准。
- 必须能看到`experiments_v2/checks/energy.py`的`--standalone`、`--capacity`、`--gpus`和`--stamp`选项，以及`reward.py`的`reward_mode="energy"`分支。旧提交`63415be`尚不含本次奖励更改，不能把它当作新奖励版本运行。

先读`AGENTS.md`，再读本说明、唯一需求的上述条款即可，不为接手通读旧路线、历史报告或全部四线进度。此任务已授权在师弟机器执行；路径和安装权限按本说明，不把原仓库的“分析窗口默认不安装、不训练”当作本次禁止执行。

## 2. SSD路径与新环境

先确认本机`ssd-data3`实际绝对路径、可用空间、账号写权限和可用GPU；不要假定它一定叫`/ssd-data3`。将查到的路径赋给`SSD_ROOT`，后续命令中的变量均使用真实值。目录规划：

```text
ssd-data3/
  HyperUAV-zdq/                 # 本次独立克隆，实验结果也在仓库output/下
  envs/hyperuav-energy312/      # 新建专用环境，位于仓库外
  .cache/conda/                # 新环境安装缓存
  .cache/pip/
  tmp/                         # 安装或打包临时空间
  hyperuav-energy_1202-results.tar.gz
```

在已确认的`SSD_ROOT`下定义并导出：

```bash
export EXP_ROOT="$SSD_ROOT/HyperUAV-zdq"
export ENV_PREFIX="$SSD_ROOT/envs/hyperuav-energy312"
export CONDA_PKGS_DIRS="$SSD_ROOT/.cache/conda"
export PIP_CACHE_DIR="$SSD_ROOT/.cache/pip"
export TMPDIR="$SSD_ROOT/tmp"
mkdir -p "$SSD_ROOT/envs" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR"
git -c core.autocrlf=true clone --depth 1 --single-branch \
  --branch param-realign-20260914 \
  https://github.com/Zrj8617/hyperjet.git "$EXP_ROOT"
```

已有同名目录或环境时先看内容，不覆盖师弟其他项目。优先用本机已有conda/mamba，在`ENV_PREFIX`新建Python **3.12**与pip；不能直接借用师弟已有训练环境，也不要把虚拟环境建进仓库。没有conda时，可在SSD用户目录安装环境管理器，不用sudo改系统Python或GPU驱动。

本次核心依赖：CUDA版`torch>=2.6.0`、`numpy>=2.3.3`、`matplotlib>=3.10.0`、**`kahypar==1.3.7`**。先看`nvidia-smi`的GPU和驱动，再按[PyTorch官方安装入口](https://pytorch.org/get-started/locally/)选择可运行于本机的稳定CUDA wheel；不要安装成CPU版，不盲目跟随最新版本，不安装本次不用的torchvision、torchaudio或可视化网页依赖。KaHyPar版本及平台发布文件见[PyPI](https://pypi.org/project/kahypar/1.3.7/)。根`requirements.txt`含旧路线依赖且可能为UTF-16，本次不必整套安装。

安装后记录Python、Torch/CUDA、NumPy、Matplotlib、KaHyPar版本，导出`pip freeze`；确认CUDA可用、能完成一个小张量的前后向，真实KaHyPar可加载`third_party/kahypar/km1_kKaHyPar_sea20.ini`。不能用假划分替代KaHyPar，也不能关闭划分超边来绕过安装问题。新机器与发送方软件版本不完全相同时如实记录，不承诺跨GPU逐位相同。

## 3. 四组实验，不能改成观测MLP消融

| 代号 | 飞行Actor | 卸载Actor | Critic | gamma | 训练种子 | 目标更新 |
|---|---|---|---|---:|---:|---:|
| HHM50 | HGNN | HGNN | MLP | 0.5 | 10 | 200 |
| HHM99 | HGNN | HGNN | MLP | 0.99 | 10 | 200 |
| MMM50 | MLP | MLP | MLP | 0.5 | 10 | 200 |
| HHH50 | HGNN | HGNN | HGNN | 0.5 | 10 | 200 |

全部**从头训练**，不用发送方旧checkpoint、不额外补种子；`observation_mode="train"`，前置MLP正常训练，不用raw/detach/frozen。

每个时隙团队奖励固定为：

```text
r = -0.5 * 全部到达DAG的实际总时延 / (60 * deadline_s)
    -0.5 * 全部UAV的实际飞行能耗 / 960 J
```

实际字段为`reward_mode="energy"`、`delay_count=60.0`、`flight_energy_ref=960.0`。`expected_arrivals=19.5`仍保留为旧纯时延配置字段，不能错用它替代新奖励的60。超时DAG也算实际时延；无DAG时飞行能耗仍计入。计算、传输、回传能耗仍记录，但不加进本版奖励。权重0.5/0.5保持不变，不因结果不好自行调参。

固定环境与算法条件：

- G0：600m地图、3个90m热点、60个移动UE、5架UAV；基础到达概率0.24、热点内乘2，带宽20MHz；UE CPU 1GHz、UAV CPU 5GHz；时隙/DDL均1s，每回合200隙；DAG及物理参数直接读取克隆代码的`config/`，不另造任务分布。
- 飞行与卸载均RL，`shared/full`；HGNN1层、hidden64、`layer_N=1`。
- 每次更新32个完整episode、32个采样worker；PPO15 epochs × 1 minibatch；GAE lambda0.95；actor/critic学习率均5e-4，其他优化超参保持仓库值。
- CPU采样＋CUDA FP32更新，关闭TF32，不开AMP、torch.compile或其他算法/数值优化。
- `placement_chunk_size=16384`、`flight_chunk_size=512`、`critic_chunk_size=512`；`placement_direct_obs`、`hgnn_relation_split`、`hgnn_relation_nonlinear`均false；六类超边与角色嵌入保持开启。
- 每10次更新，确定性评估seed1、episode0–9；第200次必须完成最后10回合评估。训练seed1保留不用。

未来如观察到完成数超过60，只记真实口径和现象，不能自行改成80。当前每step最多60个DAG，须先分清是不是子任务数、跨step累计或多worker合计；本批四组奖励分母始终为60。

## 4. 新服务器独立准备与资源安排

下面命令中的`GPU_IDS`由本机实测后设为**允许使用的物理GPU编号数组**，可以只有一张，也可以多张；不要复制发送方的GPU0/1/2分配，更不要占用师弟或别人的训练卡。保持物理编号可见后让每个子进程用`CUDA_VISIBLE_DEVICES`映射，避免外层掩码和计划编号对不上。

```bash
cd "$EXP_ROOT"
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
mkdir -p output/checks/energy_1202
"$ENV_PREFIX/bin/python" -B experiments_v2/checks/energy.py prepare \
  --root "$EXP_ROOT" --standalone --capacity 2 \
  --gpus "${GPU_IDS[@]}" --stamp 1202
```

`--standalone`从本次克隆的`config/`准备实际配置，不读取我方`observation_1202/queue.json`、旧checkpoint或旧state；计划里不能有`after`前置路径，不使用`--adopt`。`--stamp 1202`是用户本次要求保持回传名称一致：目录以本组ID固定，真实启动日期、北京时间、hostname另记元数据，不宣称在12-02实际启动。

核对生成的四个方法TOML与上节逐项一致。控制目录固定`output/runs/energy_1202/`；`queue.json`的`capacity=2`。按总耗时优先，将任务顺序设为**HHM50、HHH50、HHM99、MMM50**，先让较长任务开跑，结束一个补一个；最多只有两路正式训练。推荐在准备后用下面代码调整顺序，保持其余设置：

```bash
"$ENV_PREFIX/bin/python" - <<'PY'
import json
from pathlib import Path
p = Path("output/runs/energy_1202/queue.json")
plan = json.loads(p.read_text())
rank = {name: i for i, name in enumerate(["HHM50", "HHH50", "HHM99", "MMM50"])}
plan["jobs"].sort(key=lambda job: rank[job["code"]])
assert plan["capacity"] == 2 and "after" not in plan
assert all(job["fixed_name"] for job in plan["jobs"])
p.write_text(json.dumps(plan, ensure_ascii=False, indent=2))
PY
```

先检查CPU配额/cpuset、内存、GPU与磁盘。两路每路32worker，加更新线程会争抢CPU，不能只凭显存空闲决定并发。发送方同类进程总内存保守预算：HHM约23GiB、HHH约27GiB、MMM约15GiB，原计划额外保留20GiB；这是历史参考，不是新服务器实测。新机足够就两路运行，不足则先一路，记录原因，不强行把`capacity`加到3/4或关闭资源判断。若本机账号有容器/cgroup内存上限，以实际可用配额为准，不能把宿主机`MemAvailable`全部当作自己的额度；允许根据本机配额和首路真实内存峰值修正计划的资源预算和预留量，保留依据，不让历史20GiB预留使足够跑一路的机器一直空等。不要为了“快”改变32回合、PPO轮数或网络；必要的GPU选择、资源预算、并发和队列顺序属于本次已授权安排。

## 5. 只做必要验收，再正式后台启动

在师弟服务器运行，不在发送方机器启动任何新任务：

```bash
"$ENV_PREFIX/bin/python" -B experiments_v2/checks/energy.py verify --root "$EXP_ROOT"
"$ENV_PREFIX/bin/python" -B experiments_v2/checks/energy.py smoke \
  --root "$EXP_ROOT" --gpu "${GPU_IDS[0]}"
```

smoke会顺序验收四种实际组合，每种2回合/2worker、1次CUDA PPO及固定seed1 ep0–1评估，产物只在`output/checks/energy_1202/`，不混进正式200次。核对退出码、非法放置0、损失与梯度有限、checkpoint能读取并保存energy/60/960/正确gamma，回合回报与原始时延/飞行能耗独立重算一致。确认`smoke.json`四组齐全后，结束小检查进程，再启动正式队列。短验收失败只修具体安装、路径或启动问题，不擅自改算法，也不反复重跑已通过项目。

正式开跑前在控制目录保存：真实命令、分支/HEAD/dirty和diff、hostname、CPU配额、可用GPU、驱动与软件版本、磁盘与内存快照；不要记录令牌或密钥，不做哈希/SHA或模型指纹。`pip-freeze.txt`也放控制目录。

启动包装脚本按以下方式生成。它只在当前后台队列正常结束后检查状态并打包，不是定时监控。所有路径由参数传入，不写死我方`/data2/zrj2025`或Python路径：

```bash
cat > output/runs/energy_1202/run.sh <<'SH'
#!/usr/bin/env bash
set -euo pipefail
exp_root="$1"
env_prefix="$2"
ssd_root="$3"
cd "$exp_root"
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
"$env_prefix/bin/python" -B experiments_v2/runs/relay.py \
  --plan output/runs/energy_1202/queue.json \
  > output/runs/energy_1202/controller.log 2>&1
"$env_prefix/bin/python" - <<'PY'
import json
from pathlib import Path
control = Path("output/runs/energy_1202")
s = json.loads((control / "state.json").read_text())
assert s["phase"] == "completed"
assert len(s["jobs"]) == 4 and all(j["status"] == "completed" for j in s["jobs"])
plots = {j["code"]: {k: j.get(k) for k in ("plot_status", "summary_plot_status")}
         for j in s["jobs"]}
plots["comparison"] = s.get("groups", {})
(control / "delivery.json").write_text(json.dumps(
    {"training": "completed", "plots": plots}, ensure_ascii=False, indent=2))
PY
tar -I 'gzip -1' -cf "$ssd_root/hyperuav-energy_1202-results.tar.gz" \
  output/runs/energy_1202 \
  output/runs/s3-hgnn-hgnn-mlp-energy-gamma50_1202 \
  output/runs/s3-hgnn-hgnn-mlp-energy-gamma99_1202 \
  output/runs/s3-mlp-mlp-mlp-energy-gamma50_1202 \
  output/runs/s3-hgnn-hgnn-hgnn-energy-gamma50_1202 \
  output/checks/energy_1202
SH
nohup bash output/runs/energy_1202/run.sh \
  "$EXP_ROOT" "$ENV_PREFIX" "$SSD_ROOT" \
  > output/runs/energy_1202/launcher.log 2>&1 < /dev/null &
echo "LAUNCHER_PID=$!"
```

只启动这一个独立控制器，不再手工同时启动四条训练命令。所有训练进程使用专用环境的绝对Python路径；SSH断开后仍继续。后台失败时保留日志和原产物，不自动从头重跑、不覆盖正式目录。

## 6. 健康后立即返回，不默认守到完成

确认控制器和实际训练PID存在；实际已启动任务的日志至少完成一次真实更新，采样/PPO推进、无当前异常，`state.json`反映两路上限与余下任务排队。资源暂只允许一路时如实报告，不把排队说成已启动。检查完立即停止窗口持续监控，后台接力继续，后续任务自动补位；不新增定时任务、不持续轮询到全部完成。

向用户返回：实际路径和环境、软件版本、控制器PID及当前训练PID/GPU、各路进度、日志和产物位置、预计完成时间（北京时间，基于实测速度，注明粗估）、已知限制。不能用发送方历史ETA代替本机实测，也不能到ETA就说已完成。

## 7. 结果和图保持相同布局

```text
output/
  runs/
    energy_1202/
      queue.json / state.json / events.jsonl
      controller.log / launcher.log / run.sh
      methods/                  # HHM50/HHM99/MMM50/HHH50实际方法配置
      config/                   # 实际环境配置副本
      figures/summary/          # 四组叠加比较
      pip-freeze.txt / delivery.json
    s3-hgnn-hgnn-mlp-energy-gamma50_1202/
    s3-hgnn-hgnn-mlp-energy-gamma99_1202/
    s3-mlp-mlp-mlp-energy-gamma50_1202/
    s3-hgnn-hgnn-hgnn-energy-gamma50_1202/
      config/
      seed10/metrics.jsonl
      seed10/checkpoints/checkpoint_0001.pt ... checkpoint_0200.pt
      figures/seed10/
      figures/summary/
      summary.json
  checks/energy_1202/            # 依赖、奖励和短规模验收
```

四个实验根目录具有相同内部布局。复用`experiments_v2/runs/plot.py --seed 10 --max-update 200`：每路训练完成后串行生成seed10图及单种子summary；四路全部完成后叠加到同一组比较图。保留原英文标注、图例、3×3健康图和原样式，只生成PNG，不另写绘图脚本、不中文化、不自行美化。`plot.py`还会在指定输出下建立`figures/`，保留它真实生成的嵌套，不挪平或改名。训练根`summary.json`与绘图目录的`summary.json`职责不同，不互相覆盖。

不要直接比较新旧奖励的回报大小；最终查看原始时延、按时率、覆盖、分项能耗以及训练健康。全部按固定评估seed1 ep0–9统计；时延按DAG数合并，能耗为每回合均值，卸载比例为覆盖内子任务按任务数合并。不要改成各回合比例的简单平均。尚未最终重放就写明未做，不把训练内固定评估冒称额外checkpoint重放。

打包前应确认四路200次更新、末次10回合评估和checkpoint200齐全、关键数有限、PNG非空可读；后台原生检查保留在state/log。绘图失败只标失败，不重训；可以把训练原始结果及失败日志一起打包，但不能把图失败说成全部收尾通过。不打包环境、安装缓存、`.git`或其他人的实验；不删除原始结果。按上面的固定目录打包，接收方在独立收件目录解压，避免覆盖我方同名实验。

## 8. 本次不做什么

不改环境、任务生成、观测、网络、奖励、gamma、默认超参或worker规模来追求更好结果；不做哈希/SHA；不生成PDF；不提交或推送师弟机器的临时适配；不编辑发送方的Excel/主线现状，也不把本机记录当作第二份项目主表。不得停止发送方已挂的四路接力；这项是否取消由发送方用户另行决定。包完成后只报告位置，交给师弟人工发回，不自行上传外部网盘或发送给其他人。

正常执行不反复询问已授权事项。只有确实无法确定SSD路径、没有可用GPU/权限、或必须改变研究设置才能继续时，才说明具体缺项并等待用户；先完成不依赖该答案的工作。
