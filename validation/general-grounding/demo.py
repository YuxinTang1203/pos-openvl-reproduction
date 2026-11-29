"""Extract synchronous RGB/state via byte ranges from official public HDF5 demonstrations."""
import ast
import io
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import h5py
import httpx
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(ROOT.parents[2]/"RoboDojo"))
from XPolicyLab.utils.process_data import decode_image_bit
TASKS=("deposit_coin","play_Xylophone","plug_in_charger")

class RangeReader(io.RawIOBase):
    block=256*1024
    def __init__(self,url,size):
        self.url=url
        self.size=size
        self.offset=0
        self.cache={}
        self.http=httpx.Client(follow_redirects=True,timeout=60)
    def tell(self): return self.offset
    def seek(self,n,whence=0):
        self.offset=(0,self.offset,self.size)[whence]+n
        return self.offset
    def read(self,n=-1):
        end=self.size if n<0 else min(self.offset+n,self.size)
        data=[]
        while self.offset<end:
            idx,off=divmod(self.offset,self.block)
            if idx not in self.cache:
                start=idx*self.block
                stop=min(start+self.block,self.size)-1
                for attempt in range(3):
                    try:
                        r=self.http.get(self.url+f"?bytes={start}-{stop}",headers={"Range":f"bytes={start}-{stop}"})
                        r.raise_for_status()
                        if r.status_code!=206 or len(r.content)!=stop-start+1: raise ValueError("bad byte range")
                        self.cache[idx]=r.content
                        break
                    except (ValueError,httpx.HTTPError):
                        if attempt==2: raise
            chunk=self.cache[idx][off:off+end-self.offset]
            data.append(chunk); self.offset+=len(chunk)
        return b"".join(data)
    def readinto(self,b):
        d=self.read(len(b)); b[:len(d)]=d; return len(d)

def source_instruction(task):
    taskfile=ROOT.parents[2]/f"RoboDojo/task/RoboDojo/tasks/{task}.py"
    node=next(n for n in ast.walk(ast.parse(taskfile.read_text())) if isinstance(n,ast.FunctionDef) and n.name=="gen_instruction")
    return next(n.value for n in ast.walk(node) if isinstance(n,ast.Constant) and isinstance(n.value,str))

def extract(task,episode):
    out=ROOT/f"{task}-{episode}"
    out.mkdir(exist_ok=True)
    if (out/"home.json").exists(): return
    root="https://huggingface.co"
    repo="RoboDojo-Benchmark/RoboDojo"
    folder=f"data/RoboDojo/{task}/arx_x5/data"
    files=httpx.get(f"{root}/api/datasets/{repo}/tree/main/{folder}?limit=2",timeout=60).json()
    item=files[episode]
    url=f"{root}/datasets/{repo}/resolve/main/"+item["path"]
    reader=RangeReader(url,item["size"])
    with h5py.File(reader,"r") as f:
        paths=[]
        if (out/"schema.json").exists():
            paths=json.loads((out/"schema.json").read_text())
        else:
            f.visititems(lambda k,v:paths.append((k,list(v.shape),str(v.dtype))) if isinstance(v,h5py.Dataset) else None)
        (out/"schema.json").write_text(json.dumps(paths,indent=2))
        export(f,paths,out,task,item["path"])
    reader.http.close()

def export(f,paths,out,task,path):
    lookup={p for p,_,_ in paths}
    cameras={}
    for cam in ("cam_head","cam_left_wrist","cam_right_wrist"):
        key=next(p for p in lookup if cam in p and p.split("/")[-1] in ("rgb","color","colors"))
        rgb=f[key][0]
        image=Image.fromarray(decode_image_bit(rgb)).convert("RGB")
        file=f"home_{cam}.png";image.save(out/file)
        cameras[cam]={"image":file}
    state={}
    for key in lookup:
        name=key.split("/")[-1]
        if "state" in key.split("/")[:-1] or name.endswith(("endpose","joint_state")):
            state[name.removesuffix("s")]=np.asarray(f[key][0]).reshape(-1).tolist()
    if not state:raise ValueError("Missing robot state")
    (out/"home.json").write_text(json.dumps(dict(instruction=source_instruction(task),source=path,frame=0,home=dict(cameras=cameras,robot_state=state)),indent=2))
    print(out.name,flush=True)

if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda x:extract(*x),[(t,n) for n in (0,1) for t in TASKS]))
