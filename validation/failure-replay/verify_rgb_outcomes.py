"""Render replay-derived landmark positions and test the policy's RGB evidence path.

The replay positions seed a MuJoCo marker scene. The verifier receives only
rgb pixels, public camera calibration, and public gripper state. Colored markers
isolate geometry from open-vocabulary identification or visual tracking.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from pyrualean._backend import Ledger
from pyrualean.outcome_verification import OutcomeVerification
from pyrualean.phase_tools import ObservationPhases

CAMERAS = {"cam_head": -.21, "cam_right_wrist": .21}
MARKERS = {"target": (1, 0, 0), "contact": (1, 0, 0), "tip": (1, 0, 0),
           "support": (0, 1, 0), "rim": (0, 1, 0), "axis_point": (0, 0, 1)}


@dataclass
class PublicState:
    step: int
    right: dict


class RecordedRGB:
    CAMERAS = tuple(CAMERAS)

    def __init__(self):
        self._ledger = Ledger()
        self.step = 0

    def show(self, points, hand, opening):
        colors = {key: MARKERS[key] for key in points}
        # Center replay coordinates for a controlled, wide stereo overlap.
        offset = np.mean([*points.values(), hand], axis=0)
        self.step += 1
        self._ledger.open("replayed_motion", {}, stateful=True).ok = True
        self.arm = {"tcp_pos": list(map(float, hand)),
                    "eef_quat": [1, 0, 0, 0], "gripper": opening}
        cams = "".join(f'<camera name="{name}" pos="{x} 0 .85" fovy="48"/>'
                       for name, x in CAMERAS.items())
        bodies = []
        for key, point in points.items():
            xyz = " ".join(map(str, np.asarray(point) - offset))
            rgb = " ".join(map(str, colors[key]))
            bodies.append(f'<geom type="sphere" pos="{xyz}" size=".003" rgba="{rgb} 1"/>')
        model = mujoco.MjModel.from_xml_string(f"""
            <mujoco><visual><global offwidth="640" offheight="480"/></visual>
            <worldbody><light pos="0 0 1" dir="0 0 -1" diffuse="1 1 1" ambient=".4 .4 .4"/>
            {cams}{''.join(bodies)}</worldbody></mujoco>""")
        self.frames = {}
        with mujoco.Renderer(model, height=480, width=640) as renderer:
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            for camera in CAMERAS:
                renderer.update_scene(data, camera=camera)
                self.frames[camera] = renderer.render().copy()
        # Each snapshot uses a local rendering offset for framing, so lift and
        # stability compare positions in the shared original replay frame.
        self.offset = offset

    def image(self, camera):
        return self.frames[camera]

    def camera_meta(self, camera):
        pose = np.eye(4)
        pose[:3, 3] = self.offset + [CAMERAS[camera], 0, .85]
        focal = 240 / np.tan(np.deg2rad(24))
        return {"shape": [480, 640, 3], "extrinsic_matrix": pose.tolist(),
                "intrinsic_matrix": [[focal, 0, 320], [0, focal, 240], [0, 0, 1]]}

    def state(self):
        return PublicState(self.step, self.arm)

    def matches(self, names):
        matches = {}
        for key in names:
            channel = MARKERS[key].index(1)
            matches[key] = {}
            for camera, rgb in self.frames.items():
                signal = rgb[..., channel]
                other = np.max(np.delete(rgb, channel, axis=2), axis=2)
                rows, cols = np.nonzero(signal.astype(float) > other.astype(float) + 80)
                if rows.size:
                    matches[key][camera] = [float(rows.mean()), float(cols.mean())]
        return matches


def evaluate(replay, output):
    from pyrualean import phase_tools

    robot = RecordedRGB()
    kit = SimpleNamespace(robo=robot, workspace=output / "workspace", _displayed=[], _display=lambda _: None)
    # The simulated renderer supplies the same public read-only interface.
    original = phase_tools.supported
    phase_tools.supported = lambda item: item is robot
    try:
        phases = ObservationPhases(kit)
    finally:
        phase_tools.supported = original
    helper = OutcomeVerification(kit, phases)

    def take(hand, opening, **points):
        robot.show(points, hand, opening)
        captured = phases.observe_scene(cameras=robot.CAMERAS)
        return helper.sample_outcome(captured["snapshot_id"], robot.matches(points))["sample_id"]

    def load(name):
        return json.loads((replay / f"{name}.json").read_text())

    results = {}
    for mode in ("corrected_observation", "corrected_observation_lift_retry"):
        run = load(f"general_pickup-{mode}")
        target = np.asarray(run["boundary"]["target_xyz_m"])
        motion = [step for step in run["actions"] if step["tool"] == "move_pose"]
        before = take(motion[1]["result"]["final_xyz"], .65, target=target)
        after = take(motion[-1]["result"]["final_xyz"], .65,
                     target=target + [0, 0, run["target_lift_m"]])
        results[f"pickup_{mode}"] = helper.verify_lift(
            before, after, arm="right", min_lift_m=.1, max_slip_m=.07)

    for mode in ("incorrect_observation", "corrected_observation"):
        run = load(f"stack_blocks-{mode}")
        boundary = run["boundary"]
        nominal = np.array(boundary["nominal_middle_xyz_m"]) - [0, 0, .0175]
        observed = np.array(boundary["observed_middle_xyz_m"]) - [0, 0, .0175]
        if mode == "corrected_observation":
            observed = np.array(list(run["final_centers"].values())[1]) - [0, 0, .0175]
        before = take(observed + [0, 0, .02], 1., contact=observed)
        after = take(observed + [0, 0, .15], 1., contact=observed,
                     support=nominal + [0, -.009, 0])
        results[f"stack_{mode}"] = helper.verify_placement(
            before, after, arm="right", max_contact_gap_m=.035, max_drift_m=.025)

    for mode, field in (("recorded_actions", "pre_release"),
                        ("oracle_xyz", "before_modified_release")):
        state = load(f"09-A-l54-r1-{mode}")[field]
        tip = np.array(state["tip_xyz_m"])
        sample_id = take(state["tcp_xyz_m"], .25, tip=tip,
                         axis_point=tip + .11 * np.array(state["axis"]), rim=state["hole_xyz_m"])
        results[f"insert_{mode}"] = helper.verify_insert(
            sample_id, max_lateral_m=.006, min_depth_m=.015, max_tilt_deg=12)

    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print({name: item["status"] for name, item in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.replay, args.output)
