"""Paired replay. No labels, scene names or task-specific branches in perception."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from PIL import Image
from pyrualean.hosts.robodojo_native import _Primitives
from pyrualean.hosts.robodojo_tools import locate
from pyrualean.hosts.sam3_local import LocalSam3
from pyrualean.instruction_grounding import plan, inspect, second_camera

ROOT=Path(__file__).resolve().parent
def save(p,x): p.write_text(json.dumps(x,indent=2,default=lambda v:v.tolist()))
def run(d, sam, first="cam_head", free=False):
    dat=json.loads((d/"home.json").read_text())
    inst=dat["instruction"]
    shot=dat["home"]
    def get_image(cam):
        return Image.open(d/shot["cameras"][cam]["image"]).convert("RGB")
    work=d if first=="cam_head" else d/"right-first"
    if free: work=d/"instruction-only"
    work.mkdir(exist_ok=True)
    head=get_image(first)
    query_file=work/"query.json"
    if not query_file.exists(): save(query_file,plan(head,inst,focus=None if free else
        "Identify the receiving object that the tool or held item must interact with, and the first functional location on it involved in that interaction."))
    q=json.loads(query_file.read_text())
    vision={k:{"color":np.asarray(get_image(k))} for k in shot["cameras"]}
    scene=SimpleNamespace(get_obs=lambda:{"state":shot["robot_state"],"vision":vision})
    primitives=_Primitives(scene,sam)
    def native(name,cam):
        result=locate(primitives,name,camera=cam,include_evidence=True)
        result.pop("mask_rle",None)
        return result
    coarse_file=work/"native.json"
    if not coarse_file.exists():
        save(coarse_file,dict(object=native(q["object"],first),part=native(q["part"],first)))
    baseline=json.loads(coarse_file.read_text())
    result_file=work/"result.json"
    if result_file.exists(): return
    head_file=work/"head-part.json"
    if not head_file.exists(): save(head_file,inspect(head,inst,q,baseline["object"],first))
    decision=json.loads(head_file.read_text())
    alt=None
    if decision["needs_view"]:
        wrist=second_camera(q,baseline["object"],head.width) if first=="cam_head" else "cam_head"
        alt=inspect(get_image(wrist),inst,q,native(q["object"],wrist),wrist)
    save(result_file,dict(instruction=inst,query=q,head=decision,alternate=alt,final=alt or decision))
    print(d.name,"complete",flush=True)

if __name__=="__main__":
    import sys
    right_first = "--right-first" in sys.argv
    from urllib.request import build_opener,ProxyHandler
    from urllib.error import URLError
    from pyrualean.hosts.sam3_service import RemoteSam3
    sam=None
    for port in (47821,8765):
        url=f"http://127.0.0.1:{port}"
        try:
            with build_opener(ProxyHandler({})).open(url+"/health", timeout=2) as reply:
                if json.load(reply).get("ready"):
                    sam=RemoteSam3(url)
                    break
        except (URLError,ValueError):
            continue
    if sam is None:
        sam=LocalSam3(checkpoint=str(ROOT.parents[1]/"assets/sam3.pt"),cuda_device=0)
    for record in sorted(ROOT.glob("*/home.json")):
        if not right_first or record.parent.name.endswith("-0"):
            run(record.parent,sam,"cam_right_wrist" if right_first else "cam_head",free="--instruction-only" in sys.argv)
