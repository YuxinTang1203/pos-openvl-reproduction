"""Bind the selected mask and synchronized public observations to its target reference."""

import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .contact_face import face_on_surface, fused_landing_xy
from .hosts import robodojo_tools as tools
from .multiview_lift import CAMERAS, MODELS, ROOT, views


class SurfaceObservations:
    def __init__(self):
        self.selected = None
        self.by_reference = {}

    def capture(self, obs, camera, mask):
        state = tools._shown(obs)
        if camera not in CAMERAS or any(c not in obs.get("vision", {}) for c in CAMERAS):
            return
        source = CAMERAS.index(camera)
        self.selected = dict(
            rgb=np.stack([obs["vision"][c]["color"][..., :3] for c in CAMERAS]),
            mask=mask.copy(),
            order=[source, *[i for i in range(len(CAMERAS)) if i != source]],
            left=tools._joints(state, "left"),
            right=tools._joints(state, "right"),
        )

    def bind(self, reference, references):
        key = (reference["step"], reference["target"])
        live = {(r["step"], r["target"]) for r in references}
        self.by_reference = {k: v for k, v in self.by_reference.items() if k in live}
        if self.selected is not None:
            self.by_reference[key] = {"packet": self.selected}
        self.selected = None

    def get(self, reference):
        entry = self.by_reference.get((reference["step"], reference["target"]))
        if entry is None:
            return {"status": "no_packet"}
        if "result" in entry:
            return entry["result"]
        with tempfile.TemporaryDirectory(prefix="contact-surface-") as temp:
            src, dest = Path(temp) / "input.npz", Path(temp) / "surface.json"
            packet = entry.pop("packet")
            camera = packet["order"][0]
            cameras = views({side: packet[side] for side in ("left", "right")})
            seed = np.r_[reference["xyz_m"][:2], reference["top_z_m"]]
            face = face_on_surface(packet["rgb"][camera], cameras[camera], packet["mask"], seed)
            if face is None:
                entry["result"] = {"status": "face_unavailable"}
                return entry["result"]
            np.savez(src, **packet)
            env = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join(
                    map(str, (ROOT / "source/src", MODELS / "deps", MODELS / "map-anything-main"))
                ),
            )
            env.pop("PYTHONHOME", None)
            try:
                proc = subprocess.run(
                    [
                        str(ROOT / ".venv/bin/python"),
                        "-m",
                        "pyrualean.metric_surface",
                        str(src),
                        str(dest),
                        str(MODELS),
                    ],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=120,
                    text=True,
                )
                point = json.loads(dest.read_text()) if proc.returncode == 0 else None
                xy = fused_landing_xy(seed, point, face)
                result = dict(
                    status="measured" if xy is not None else "unavailable",
                    xyz=None if xy is None else [*xy.tolist(), float(seed[2])],
                    face_xyz=face.tolist(),
                    map_xyz=point,
                )
                if proc.returncode:
                    result["error"] = proc.stderr[-500:]
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                result = dict(status="unavailable", error=str(exc))
        entry["result"] = result
        return result
