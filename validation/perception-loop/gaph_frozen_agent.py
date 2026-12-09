"""Exercise the production PyRUA main agent on a recorded, read-only geometry request."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from PIL import Image

from gaph_discovery import ROOT, collect
from replay import FrozenSegmenter
from pyrualean.arms import ArmToolkit
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
from pyrualean.migrations import configure_migration, migration_prompt
from pyrualean.openai_runtime import run_openai_agent
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from pyrualean.sam3_grasp import bind


class RecordedEnv:
    def __init__(self, frames, task):
        from hexashell.vision.cameras import WRIST_MOUNT

        self.observation = dict(state={}, vision={}, instruction=task)
        for arm in kin.ARMS:
            camera = frames.get(f"cam_{arm}_wrist")
            pose = kin.fk(arm, np.zeros(6)) if not camera else camera["view"].pose @ np.linalg.inv(WRIST_MOUNT)
            self.observation["state"][arm+"_arm_joint_state"] = [0.]*6
            self.observation["state"][arm+"_ee_joint_state"] = [1.]
            self.observation["state"][arm+"_ee_pose"] = [*pose[:3, 3], *kin.quat_wxyz(pose[:3, :3])]
        self.observation["vision"] = {name: {"color": frame["rgb"]} for name, frame in frames.items()}

    def get_obs(self):
        return self.observation

    def get_status(self):
        return dict(step=0, step_limit=200)

    def step(self, _):
        raise RuntimeError("The recorded observation is read-only")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    _, manifest, frozen = collect(args.dataset)
    snapshot = frozen["development"][0]
    frames, measurement = snapshot["frames"], snapshot["measurement"]
    task = ("Inspect the recorded, already-bound instance 1. Call task_geometry('1', "
            "required_fields=['region_3d']) next. Resolve its missing 3D region using a new validated "
            "geometry program made for the returned observation and available operators. "
            "Print the resulting region or the stop reason, and finish this diagnostic. "
            "The snapshot is read-only, with no robot actions needed.")
    env = RecordedEnv(frames, task)
    recorded_masks = FrozenSegmenter(measurement["label"],
        {name: frame["rgb"] for name, frame in frames.items()},
        {name: [frame["mask"]] for name, frame in frames.items()})
    with patch("pyrualean.hosts.hexashell_perception.Sam3Client", return_value=recorded_masks):
        toolkit = NativeToolkit(env, None, args.out, colour_only=True, hexashell_sam3_url="frozen")
    images = {}
    for name, frame in frames.items():
        buffer = BytesIO()
        Image.fromarray(frame["rgb"]).save(buffer, format="PNG")
        path = args.out / f"{name}.png"
        path.write_bytes(buffer.getvalue())
        images[path.name] = buffer.getvalue()
    try:
        robo = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives="no-vla")
        kit = ArmToolkit(robo, arm="cells", workspace=args.out/"workspace", max_turns=4,
                         program_timeout_s=120, images="on-demand", feedback="pure")
        config = json.loads((ROOT / "source/integrations/migrations/general_harness/ablation_fusion.json").read_text())
        config["openvl"]["config"] = str(ROOT / "source/integrations/migrations/openvl/capabilities_visual.yml")
        config["gaph"] = dict(local=False, active_view=False, online=True)
        configure_migration(kit, config, task=task, initial_images=images)
        cam, first = next(iter(frames.items()))
        measurement = {**measurement, "instance_id": "1"}
        target = bind(toolkit._primitives, env.get_obs(), cam, first["mask"], measurement["label"],
                      measurement["center_xyz"], measurement["top_z"], 0, view=first["view"])
        record = kit.gaph.state.adaptive_observation("1", measurement, frames, target, 0)
        record["episode_id"] = kit.gaph.episode
        kit.gaph.event("gaph_frozen_primary", layout=snapshot["scope"], instance_id="1",
                       observation_refs=[f"{frame['frame_id']}:{frame['mask_id']}" for frame in frames.values()],
                       fields=list(measurement))
        started = monotonic()
        result = run_openai_agent(migration_prompt(task, kit), list(args.out.glob("cam_*.png")), kit,
            model=os.environ["PYRUALEAN_MODEL"], base_url=os.environ["PYRUALEAN_BASE_URL"],
            api_key=os.environ["OPENAI_API_KEY"], max_turns=4, max_requests=4, budget_s=180.,
            request_timeout_s=44., extra_body=dict(seed=1700, temperature=0., enable_thinking=False,
                chat_template_kwargs={"enable_thinking": False}), out_dir=args.out, max_tokens=1000,
            nudges=0, image_max_side=384)
        (args.out/"result.json").write_text(json.dumps(dict(kind="recorded_main_agent_probe",
            layout=snapshot["scope"], dataset_sha256=manifest["dataset_sha256"], seconds=monotonic()-started,
            native_steps=0, generation=result), indent=2, default=str)+"\n")
    finally:
        toolkit.close()


if __name__ == "__main__":
    main()
