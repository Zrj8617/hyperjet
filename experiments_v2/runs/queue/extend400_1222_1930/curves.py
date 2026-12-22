"""用现有看板入口同步包含完整前段的续训日志，末次写完后退出。"""
import json
import os
from pathlib import Path
import sys
import time

os.environ["AIM_UI_TELEMETRY_ENABLED"]="0"
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"env"))
from experiments_v2.runs.tracking import LogReader

output=here.parents[2]
track=output/"tracking_envsteps"
queue=here/"state.json"
reader=LogReader(output/"runs",track/here.name,[],board_spec=track/"tensorboard_selected.json",queue=queue)
try:
    while True:
        state=json.loads(queue.read_text())
        done=not state["pending"] and all(j["status"] in ("done","blocked","failed") for j in state["jobs"].values())
        count=reader.poll()
        if done and count==0:
            break
        if count<1000:
            time.sleep(10)
finally:
    reader.close()

