"""把服务器训练日志增量投影到TensorBoard和Aim，保留原始指标。"""

import argparse
import json
import os
import re
import signal
import tomllib
from pathlib import Path
import time

from aim import Run
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.compat.proto.tensor_pb2 import TensorProto
from tensorboard.plugins.custom_scalar import layout_pb2, metadata
from tensorboard.plugins.text.summary_v2 import text_pb
from tensorboard.summary.writer.event_file_writer import EventFileWriter


def display_name(name):
    """沿用用户确认的网络和折扣简称。"""
    import re
    name = name.replace('hgnn', 'H').replace('mlp', 'M').replace('raw', 'N')
    name = re.sub(r'(?<=[HMN])-(?=[HMN](?:[-_0-9]|$))', '', name)
    return name.replace('gamma50', '50').replace('gamma99', '99')


def scalar_values(row, config):
    """按现有日志字段分类，两端共用同一组值和单位。"""
    if row['kind'].startswith(('baseline_', 'sweep_')):
        group = '08_sweep' if row['kind'] == 'sweep_episode' else '07_baselines'
        subset = row['kind'] + '_' + row['policy']
        if row['kind'] == 'sweep_episode':
            subset += f"_p{row['arrival_probability']}_bw{row['bandwidth_mhz']}"
        return {f'{group}/{subset}/{field}': float(value)
                for field, value in row.items()
                if field not in ('kind', 'policy', 'seed', 'episode')
                and isinstance(value, (int, float, str))}
    if row.get('epochs') and config['method'].get('reward_mode') == 'v1':
        # 每个点对应一个更新批，五轮完整记录仍留在原日志。
        row = row.copy()
        epochs = row.pop('epochs')
        aliases = {'actor_norm': 'actor_grad_norm', 'critic_norm': 'critic_grad_norm',
                   'flight_clip': 'flight_clip_fraction', 'placement_clip': 'placement_clip_fraction',
                   'flight_loss': 'flight_policy_loss', 'placement_loss': 'placement_policy_loss'}
        for field in epochs[0]:
            row[aliases.get(field, field)] = sum(e[field] for e in epochs) / len(epochs)
    subset = 'train' if row['kind'] in ('update', 'train_episode', 'training_window') else 'eval'
    values = {}
    for field, value in row.items():
        if field in ('update', 'seed', 'episode', 'episode_count') or not isinstance(value, (float, int)):
            continue
        if field.startswith('episode_return'):
            group = '01_reward'
        elif field.startswith(('average_delay_s', 'on_time_rate', 'timeout_rate', 'pending_rate')) or field.endswith('energy_j'):
            group = '02_performance'
        elif field.startswith(('covered_', 'uncovered_')) or field in ('offers','completed','timed_out','invalid_placements','total_delay_s'):
            group = '03_coverage_offload'
        elif field.endswith(('_s','_mb','_mb_sum','_mb_max')):
            group = '05_runtime'
        else:
            group = '04_health'
        values[f'{group}/{subset}/{field}'] = float(value)
    if 'flight_log_std' in row:
        items = row['flight_log_std']
        for dim in range(2):
            values[f'04_health/{subset}/flight_log_std_{dim}'] = sum(x[dim] for x in items)/len(items)
    method = config.get('method', {})
    if method.get('reward_mode') == 'energy' and 'total_delay_s' in row:
        count = row.get('episode_count',method.get('episodes_per_update',32)) if subset == 'train' else method['evaluation_episodes']
        ddl = config['environment']['scheduling']['deadline_s']
        values[f'01_reward/{subset}/delay_term'] = -0.5*row['total_delay_s']/count/(method['delay_count']*ddl)
        values[f'01_reward/{subset}/flight_term'] = -0.5*row['flight_energy_j']/method['flight_energy_ref']
    return values


def make_layout(replay=False):
    """按先性能、后拆分、再诊断排列TensorBoard面板。"""
    layout = layout_pb2.Layout()
    groups = {
        '01 Overview (X: environment interaction steps)': [('Training return',['01_reward/train/episode_return']),
                        ('Evaluation delay (s)',['02_performance/eval/average_delay_s']),
                        ('On-time rate (0-1)',['02_performance/eval/on_time_rate']),
                        ('Flight energy (J/episode)',['02_performance/eval/flight_energy_j'])],
        '01 Trends (5 recorded points; raw retained)': [('Training return MA5',['01_reward/train/episode_return_ma5']),
                        ('Evaluation return MA5',['01_reward/eval/episode_return_ma5']),
                        ('Evaluation delay MA5',['02_performance/eval/average_delay_s_ma5'])],
        '02 Reward components': [(f'{subset}: {field}', [f'01_reward/{subset}/{field}'])
                                for subset in ('train','eval')
                                for field in ('episode_return','delay_term','flight_term')],
        '03 Coverage and offload': [('Coverage',['03_coverage_offload/eval/covered_share']),
            ('Offload proportions',[f'03_coverage_offload/eval/covered_task_{p}_share' for p in ('ue','manager','neighbor')])],
        '04 Training health': [(f,[f'04_health/train/{actor}_{f}' for actor in ('flight','placement')]) for f in ('entropy','approx_kl','clip_fraction','grad_norm')],
    }
    if replay:
        del groups['01 Trends (5 recorded points; raw retained)']
        del groups['02 Reward components']
        groups['04 Training health'] = [
            (field, [f'04_health/train/{head}_{field}' for head in ('flight', 'placement')])
            for field in ('entropy', 'clip_fraction', 'policy_loss')
        ] + [(field, [f'04_health/train/{field}'])
             for field in ('value_loss', 'actor_grad_norm', 'critic_grad_norm')]
    for name, charts in groups.items():
        category = layout.category.add(title=name, closed=name.startswith(('03','04')))
        for title, tags in charts:
            chart = category.chart.add(title=title)
            chart.multiline.tag.extend('^'+tag+'$' for tag in tags)
    return Summary(value=[Summary.Value(tag=metadata.CONFIG_SUMMARY_TAG,
        metadata=metadata.create_summary_metadata(), tensor=TensorProto(dtype=7,string_val=[layout.SerializeToString()]))])


class LogReader:
    """按文件偏移读取完整JSON行，将更新和评估写入两个显示后端。"""

    def __init__(self, root, output, include, archive=None, board_spec=None, queue=None):
        """恢复转换进度，正式与归档实验均自动发现。"""
        self.root, self.output = root.resolve(), output.resolve()
        self.queue = queue
        self.aim_runs = {}
        self.archive = archive.resolve() if archive else None
        self.output.mkdir(parents=True, exist_ok=True)
        self.state_path = self.output/'state.json'
        self.writers = {}
        self.events = self.output/'tensorboard'
        self.board = None
        if board_spec is not None:
            spec = json.loads(board_spec.read_text(encoding='utf-8'))
            self.board = board_spec.with_suffix('')
            self.board.mkdir(parents=True, exist_ok=True)
            self.hidden_runs = tuple(spec['hide_prefixes'])
            self.merged_runs = spec['merge']
            runs = {str(file.parent.relative_to(self.events))
                    for file in self.events.rglob('events.out.tfevents.*')}
            for name in runs:
                self.link_events(name)
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
        else:
            self.state = {'files':{}}
        self.state.pop('existing', None)
        for path in include:
            self.state['files'].setdefault(str(path.resolve()), {'offset':0,'last':{}})

    def link_events(self, name):
        """只给看板保留选定实验，并把同一种子的续跑指向同一目录。"""
        if self.board is None or name.lower().startswith(self.hidden_runs):
            return
        target = self.board/self.merged_runs.get(name, name)
        target.mkdir(parents=True, exist_ok=True)
        for event in (self.events/name).glob('events.out.tfevents.*'):
            link = target/event.name
            if not link.exists():
                link.hardlink_to(event)

    def get_writer(self, name):
        """同一显示目录在本次进程内复用一个事件文件。"""
        if name not in self.writers:
            self.writers[name] = EventFileWriter(str(self.events/name), flush_secs=10)
            self.link_events(name)
        return self.writers[name]

    def close(self):
        """关闭各实验的事件写入器。"""
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()
        for run in self.aim_runs.values():
            run.close()
        self.aim_runs.clear()

    def sources(self):
        """列出正式和归档目录的种子日志，不读取临时检查。"""
        if self.queue:
            # 从正式组目录读取相对链接，避免 .jobs 实体与链接重复接入。
            groups = json.loads(self.queue.read_text())['groups']
            return sorted(p for group in groups.values()
                          for p in Path(group).glob('seed*/metrics.jsonl') if p.is_file())
        paths = list(self.root.glob('**/seed*/metrics.jsonl'))
        if self.archive:
            paths.extend(self.archive.glob('**/seed*/metrics.jsonl'))
        return sorted({path.resolve() for path in paths})

    def run_name(self, path):
        """显示名保留来源层级，归档单独标记。"""
        if path.is_relative_to(self.root):
            return display_name(str(path.parent.relative_to(self.root)))
        if self.archive and path.is_relative_to(self.archive):
            return 'archive/' + display_name(str(path.parent.relative_to(self.archive)))
        return display_name(path.parent.parent.name) + '/' + path.parent.name

    def save(self):
        """正常写回转换偏移，不修改原日志。"""
        temporary=self.state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.state,ensure_ascii=False,indent=2))
        temporary.replace(self.state_path)

    def configuration(self,path,row):
        """统一两种日志配置结构，并读取实际环境时长。"""
        config = dict(row)
        config['method'] = dict(row.get('method',row))
        environment = dict(row.get('environment',{}))
        for directory in (path.parent/'config',path.parent.parent/'config'):
            scheduling = directory/'scheduling.toml'
            if scheduling.exists() and 'scheduling' not in environment:
                environment['scheduling'] = tomllib.loads(scheduling.read_text())['scheduling']
        config['environment'] = environment
        return config

    def axis_step(self,row,config,state):
        """使用真实环境步数，旧完整回合按实际批次及时长换算。"""
        if row['kind'].startswith(('baseline_','sweep_')):
            return int(row.get('episode',0))
        if 'env_steps' in row: return int(row['env_steps'])
        method = config['method']
        slots = config['environment'].get('scheduling',{}).get('arrival_slots',state.get('episode_slots'))
        episodes = method.get('episodes_per_update',config.get('episodes_per_update'))
        if slots is None or episodes is None:
            return None
        return int(row['update']*episodes*slots)

    def training_window(self,state):
        """从已完成episode汇总真实均值和按DAG加权的性能。"""
        rows = state.pop('training_rows',[])
        if not rows: return None
        result = dict(kind='training_window',episode_count=len(rows))
        for key in ('episode_return','flight_energy_j','compute_energy_j','tx_energy_j','return_energy_j'):
            result[key] = sum(row[key] for row in rows)/len(rows)
        totals = ('offers','completed','timed_out','total_delay_s','covered_offers','covered_completed',
                  'uncovered_offers','uncovered_completed','covered_tasks','invalid_placements')
        for key in totals: result[key] = sum(row[key] for row in rows)
        for field,numerator,denominator in (
            ('average_delay_s','total_delay_s','offers'),('on_time_rate','completed','offers'),
            ('covered_share','covered_offers','offers'),('covered_on_time_rate','covered_completed','covered_offers'),
            ('uncovered_on_time_rate','uncovered_completed','uncovered_offers')):
            result[field] = result[numerator]/result[denominator] if result[denominator] else 0.
        if self.queue:
            result['pending'] = sum(r['pending'] for r in rows)
            result['timeout_rate'] = result['timed_out']/result['offers']
            result['pending_rate'] = result['pending']/result['offers']
            result['ue_tx_energy_j'] = sum(r['ue_tx_energy_j'] for r in rows)/len(rows)
        for prefix in ('covered','uncovered'):
            count = result[prefix+'_offers']
            result[prefix+'_average_delay_s'] = sum(row[prefix+'_average_delay_s']*row[prefix+'_offers'] for row in rows if row[prefix+'_offers'])/count if count else 0.
        for kind in ('ue','manager','neighbor'):
            key='covered_task_'+kind+'_share'
            result[key]=sum(row[key]*row['covered_tasks'] for row in rows if row['covered_tasks'])/result['covered_tasks'] if result['covered_tasks'] else 0.
        return result

    def poll(self):
        """增量读取各日志，评估全保留，online健康按6400时隙抽点。"""
        for path in self.sources():
            self.state['files'].setdefault(str(path),{'offset':0,'last':{}})
        count=0
        keys=sorted(self.state['files'],key=lambda key:('online' not in key,key))
        for key in keys:
            state=self.state['files'][key]
            path=Path(key)
            if not path.exists() or path.stat().st_size==state['offset']: continue
            if path.stat().st_size<state['offset']: raise ValueError('来源日志被覆盖：'+key)
            rows=[]
            config=state.get('config')
            with path.open('rb') as stream:
                stream.seek(state['offset'])
                while line:=stream.readline():
                    if not line.endswith(b'\n'): break
                    state['offset']=stream.tell()
                    # 只解码要显示的记录，避免每次交互的几十个健康量挤占评估导入。
                    kind_match=re.search(rb'"kind"\s*:\s*"([^" ]+)"',line)
                    if not kind_match: continue
                    kind=kind_match[1].decode()
                    if kind in ('prefill','evaluation_episode'): continue
                    if kind=='configuration':
                        config=self.configuration(path,json.loads(line));state['config']=config;continue
                    if config is None: continue
                    online='num_envs' in config['method']
                    if kind=='train_episode' and not online:
                        match=re.search(rb'"slot_count"\s*:\s*(\d+)',line)
                        if match: state['episode_slots']=int(match[1])
                        continue
                    if kind=='train_episode' and online:
                        row=json.loads(line)
                        state.setdefault('training_rows',[]).append(row)
                        state['training_step']=row['env_steps']
                        if self.queue and len(state['training_rows']) == config['method']['num_envs']:
                            rows.append((self.training_window(state), row['env_steps']))
                        continue
                    if kind=='update' and online and not self.queue:
                        match=re.search(rb'"env_steps"\s*:\s*(\d+)',line)
                        if not match: continue
                        step=int(match[1]);bucket=step//6400
                        if bucket<=state.get('health_bucket',-1): continue
                        state['health_bucket']=bucket
                        if state.get('training_rows'):
                            window=self.training_window(state)
                            rows.append((window,state['training_step']))
                    if kind not in ('update','evaluation','baseline_episode','baseline_summary','baseline_comparison','sweep_episode'): continue
                    row=json.loads(line)
                    step=self.axis_step(row,config,state)
                    if step is None:
                        state['axis_error']='Missing episodes_per_update or episode length; no invented mapping'
                        continue
                    rows.append((row,step))
                    if len(rows)>=1000: break
            if not self.queue and state.get('training_rows') and state.get('health_bucket',0)*6400 <= state.get('training_step',0):
                window=self.training_window(state)
                rows.append((window,state['training_step']))
            if not config or not rows:
                self.save();continue
            name=self.run_name(path)
            writer=self.get_writer(name)
            aim_run = self.aim_runs.get(name)
            if aim_run is None:
                repo = self.output.parent/'aim' if self.queue else self.output/'aim'
                aim_run=Run(state.get('aim_id'),repo=str(repo),experiment=name.rsplit('/',1)[0],
                            system_tracking_interval=None,capture_terminal_logs=False,log_system_params=False)
                aim_run.name=name
                state['aim_id']=aim_run.hash
                method=config['method']
                aim_run['configuration']=config
                aim_run['source']=key
                aim_run['source_group']='archive' if self.archive and path.is_relative_to(self.archive) else 'runs'
                aim_run['axis']='environment steps; baseline/sweep use episode'
                aim_run['seed']=int(path.parent.name.removeprefix('seed'))
                aim_run['hparams']={k:method[k] for k in ('gamma','reward_mode','observation_mode','flight_encoder','placement_actor','critic','train_seed','placement_average') if k in method}
                if self.queue:
                    self.aim_runs[name] = aim_run
            if not state.get('initialized'):
                writer.add_event(Event(wall_time=time.time(),summary=make_layout(self.queue is not None)))
                text=dict(configuration=config,axis='Cumulative environment interaction steps',
                          health_sampling='online: one raw observation per 6400 environment steps',
                          training_return='completed-episode mean; MA5 uses five displayed records; evaluations unmodified')
                if self.queue:
                    text.update(health_sampling='Each update, mean of PPO epochs',
                                training_return='Mean of concurrent completed episodes, no smoothing')
                writer.add_event(Event(wall_time=time.time(),summary=text_pb('06_configuration',json.dumps(text,ensure_ascii=False,indent=2))))
                state['initialized']=True
            try:
                # 优先写固定评估，健康量不会阻塞同一来源的完整评估。
                rows.sort(key=lambda item:(item[0]['kind']!='evaluation',item[1]))
                for row,step in rows:
                    kind=row['kind'];series=kind
                    if 'policy' in row: series+='/'+row['policy']
                    if kind=='sweep_episode':series+=f"/{row['arrival_probability']}/{row['bandwidth_mhz']}"
                    if step<=state['last'].get(series,-1):continue
                    if not self.queue and kind in ('evaluation','training_window','update'):
                        histories=state.setdefault('history',{}).setdefault(kind,{})
                        for field in ('episode_return','average_delay_s'):
                            if field not in row:continue
                            history=histories.setdefault(field,[]);history.append(row[field]);del history[:-5]
                            row[field+'_ma5']=sum(history)/len(history)
                    values=scalar_values(row,config)
                    writer.add_event(Event(wall_time=time.time(),step=step,summary=Summary(value=[
                        Summary.Value(tag=tag,simple_value=value) for tag,value in values.items()])))
                    for tag,value in values.items():
                        group,subset,field=tag.split('/')
                        aim_run.track(value,name=group+'/'+field,step=step,context={'subset':subset})
                    state['last'][series]=step;state['records']=state.get('records',0)+1;count+=1
            finally:
                if not self.queue:
                    aim_run.close()
            writer.flush()
            print(json.dumps({'run':name,'last':state['last'],'offset':state['offset'],'source':key}),flush=True)
            self.save()
        self.save()
        return count


def main():
    """运行一次历史导入或持续读取新实验日志。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('output/runs'))
    parser.add_argument('--archive',type=Path,default=Path('output/archive'))
    parser.add_argument('--output',type=Path,default=Path('output/tracking'))
    parser.add_argument('--include',type=Path,nargs='*',default=[])
    parser.add_argument('--board-spec', type=Path)
    parser.add_argument('--queue', type=Path, help='从队列状态发现各组正式种子，独立保存读取位置')
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--interval',type=float,default=10)
    options=parser.parse_args()
    os.environ.setdefault('AIM_UI_TELEMETRY_ENABLED','0')
    reader=LogReader(options.root,options.output,options.include,options.archive,options.board_spec,options.queue)
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while not stopped:
            count=reader.poll()
            if count:
                print(f'已同步{count}条指标记录',flush=True)
            if stopped or not options.watch:
                break
            time.sleep(options.interval)
    finally:
        reader.close()


if __name__=='__main__':
    main()
