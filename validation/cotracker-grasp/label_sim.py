"""Post-run selected-instance labels. This file is never imported by a controller."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from pyrualean.hosts import robodojo_kinematics as kin


def label_motion(frames, poses, selected, reference):
    first,last=frames[reference],frames[-1]
    f0,f1=poses[reference],poses[-1];p0,p1=kin.tcp(f0),kin.tcp(f1)
    rotation=f1[:3,:3]@f0[:3,:3].T;details={};carried=[]
    for name,root in first['positions'].items():
        root=np.array(root);end=np.array(last['positions'][name]);rise=float(end[2]-root[2])
        drift=float(np.linalg.norm(end-(p1+rotation@(root-p0))))
        peak=max(float(np.array(f['positions'][name])[2]-root[2]) for f in frames[reference:])
        details[name]=dict(rise_m=rise,peak_rise_m=peak,rigid_drift_m=drift)
        if rise>=.025 and drift<=.025 and np.linalg.norm(root-p0)<=.11:carried.append(name)
    d=details[selected]
    status=('carried' if carried==[selected] else 'wrong_object' if carried else
            'dropped' if d['peak_rise_m']>=.015 and d['rise_m']<.010 else
            'stationary' if abs(d['rise_m'])<.010 else 'unscored')
    return dict(label=status,carried=carried,details=details,tcp_lift_m=float(p1[2]-p0[2]))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();rows=[]
    for packet in sorted(a.root.glob('*/clip.npz')):
        truth=json.loads((packet.parent/'truth.json').read_text())
        with np.load(packet) as x:
            poses=[kin.fk(str(x['arm']),q) for q in x['joints']];reference=int(x['motion_start'])
        result=label_motion(truth['frames'],poses,truth['selected'],reference)
        rows.append(dict(id=packet.parent.name,packet=str(packet.relative_to(a.root)),
            packet_sha256=hashlib.sha256(packet.read_bytes()).hexdigest(),
            condition=truth['condition'],**result))
    (a.root/'labels.json').write_text(json.dumps(dict(samples=rows),indent=2));print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
