from archive import BASE, OUT, samples, frames, videos, views, robot_joints
from pyrualean.contact_face import face_on_surface, measure
import numpy as np, json

rows = []
for d in sorted(BASE.glob("*/new")):
    if not (d / "calls.jsonl").exists():
        continue
    joints = robot_joints(d)
    for t, q, b, m, k in samples(d):
        if not b.get("center_xyz") or b.get("top_z") is None:
            continue
        rgb = frames(videos(d), [t])[:, 0]
        cams = views(joints[t])
        seed = np.r_[b["center_xyz"][:2], b["top_z"]]
        a = face_on_surface(rgb[0], cams[0], m, seed)
        s = measure(rgb, cams, seed, [~m, None, None])
        rows.append(
            dict(
                key=d.parent.name + "-" + k,
                face_xy=None if a is None else a.tolist(),
                stereo=None if s is None else s.tolist(),
            )
        )
(OUT.parent / "contact-localization-ab" / "face-source.json").write_text(
    json.dumps(rows, indent=2)
)
