"""Evaluate returned points against the visible mug mesh along their original head ray."""
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation


def world_triangles(asset, pose):
    stage = Usd.Stage.Open(str(asset))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/root/visual/model"))
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
    if not np.all(counts == 3):
        raise ValueError("Expected a triangulated visual asset")
    pts = np.array(mesh.GetPointsAttr().Get())
    local = np.array(UsdGeom.XformCache().ComputeRelativeTransform(mesh.GetPrim(),stage.GetDefaultPrim())[0])
    pts = pts @ local[:3,:3] + local[3,:3]
    w,x,y,z = pose["quat_wxyz"]
    pts = Rotation.from_quat([x,y,z,w]).apply(pts) + pose["position_m"]
    return pts[np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)]


def nearest_surface_distance(triangles, xyz):
    # Minimise distance over interiors and boundary segments of the visual mesh.
    a,b,c = triangles.transpose(1,0,2)
    normal = np.cross(b-a,c-a)
    area2 = np.sum(normal*normal,axis=1)
    inside = area2 > 0
    best = np.full(len(a),np.inf)
    for start,end in ((a,b),(b,c),(c,a)):
        edge = end-start
        delta = xyz-start
        length2 = np.sum(edge*edge,axis=1)
        u = np.divide(np.sum(delta*edge,axis=1),length2,out=np.zeros_like(length2),where=length2>0)
        best = np.minimum(best,np.linalg.norm(delta-np.clip(u,0,1)[:,None]*edge,axis=1))
        inside &= np.sum(np.cross(edge,delta)*normal,axis=1)>=0
    if inside.any():
        height = np.abs(np.sum((xyz-a[inside])*normal[inside],axis=1))/np.sqrt(area2[inside])
        best[inside] = np.minimum(best[inside],height)
    return float(best.min())


def surface_point(triangles, camera, rc):
    E,K = np.array(camera["extrinsic_matrix"]),np.array(camera["intrinsic_matrix"])
    r,c = rc
    ray = E[:3,:3] @ [(c-K[0,2])/K[0,0],-(r-K[1,2])/K[1,1],-1]
    origin = E[:3,3]
    a,b,d = triangles.transpose(1,0,2)
    e1,e2 = b-a,d-a
    h = np.cross(ray,e2)
    det = np.sum(e1*h,axis=1)
    ok = np.abs(det)>1e-13
    inv = np.divide(1,det,where=ok,out=np.zeros_like(det))
    v0 = origin-a
    u = inv*np.sum(v0*h,axis=1)
    q = np.cross(v0,e1)
    v = inv*(q @ ray)
    t = inv*np.sum(e2*q,axis=1)
    hits = t[ok & (u>=0) & (v>=0) & (u+v<=1) & (t>0)]
    return None if hits.size==0 else origin + ray*hits.min()


if __name__ == "__main__":
    here=Path(__file__).resolve().parent
    folder=here/"run-active"
    assets=here.parents[2]/"RoboDojo/Assets"
    mugs=json.loads((assets/"Eval_Layout/RoboDojo/arx_x5/0/hang_mugs_0.json").read_text())["Rigid"]["mug"]
    capture=json.loads((folder/"capture.json").read_text())
    out=[]
    methods = ["cycle-replay", "cycle-manual-head"]
    if (folder/"cycle-multi.json").exists():
        methods.append("cycle-multi")
    for method in methods:
        for row,mug,trial in zip(json.loads((folder/(method+".json")).read_text()),mugs,capture["targets"],strict=True):
            if row["xyz_m"] is None:
                continue
            shot=trial.get("active_capture",capture["home"])
            triangles=world_triangles(assets/f"Object/RoboDojo/Rigid/mug/{mug['category_idx']:05d}/object.usdz",
                                  shot["offline_ground_truth"][mug["label"]])
            surface=surface_point(triangles,shot["cameras"]["cam_head"],row["source_rc"])
            out.append(dict(nearest_mug_surface_mm=1000*nearest_surface_distance(triangles,np.asarray(row["xyz_m"])),method=method,query=row["query"],reference_xyz_m=None if surface is None else surface.tolist(),
                            error_mm=None if surface is None else float(1000*np.linalg.norm(surface-row["xyz_m"]))))
    (folder/"cycle-surface-errors.json").write_text(json.dumps(out,indent=2))
    print(out)
