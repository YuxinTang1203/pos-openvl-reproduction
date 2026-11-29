"""Exercise mug view and staging tools with native IK, RGB and CPU MuJoCo contacts.

The fixture supplies the initial target and approximate landmarks. Color masking
stands in for SAM3. Only the final scorer reads the simulated mug pose.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from pyrualean import mug_staging
from pyrualean.hosts import robodojo_kinematics as kin, robodojo_native as native
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.hosts import robodojo_tools as tools
from pyrualean.phase_tools import ObservationPhases
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multiview-perception"))
from compare import CAMERAS, model_xml


START = np.array([.15, -.08, kin.TABLE_Z])
PAD = np.array([.15, -.22])
HOME = {"left": [-.224, -.20, .361, -.535, .232, -.333],
        "right": [.220, -.20, .359, -.532, -.239, .329]}


def scene_xml(case):
    root = ET.fromstring(model_xml("box", False))
    world = root.find("worldbody")
    for body in world.findall("body"):
        world.remove(body)
    mug = ET.SubElement(world, "body", name="mug", pos=" ".join(map(str, START)))
    ET.SubElement(mug, "freejoint", name="mug")
    ET.SubElement(mug, "geom", name="mug_body", type="cylinder", pos="0 0 .04",
                  size=".029 .04", mass=".055", rgba=".84 .09 .08 1", friction="2 .03 .001")
    for name, line in (
        ("upper", "0 .027 .061 0 .052 .060"),
        ("outer", "0 .052 .060 0 .053 .031"),
        ("lower", "0 .053 .031 0 .027 .029"),
    ):
        ET.SubElement(mug, "geom", name=f"handle_{name}", type="capsule", fromto=line,
                      size=".004", mass=".002", rgba=".11 .78 .12 1")
    if case == "blocked":
        ET.SubElement(world, "geom", type="box", pos=".15 -.008 .812", size=".057 .009 .047",
                      rgba=".5 .5 .6 1")
    ET.SubElement(world, "geom", type="capsule", fromto=".00 .067 .94 .08 .067 .94",
                  size=".004", rgba=".12 .45 .90 1")
    actuators = ET.SubElement(root, "actuator")
    contacts = ET.SubElement(root, "contact")
    constraints = ET.SubElement(root, "equality")
    for arm in kin.ARMS:
        anchor = f"{arm}_anchor"
        mount = f"{arm}_hand"
        ET.SubElement(world, "body", name=anchor, mocap="true", pos="0 0 1")
        hand = ET.SubElement(world, "body", name=mount, pos="0 0 1")
        ET.SubElement(hand, "freejoint", name=mount)
        ET.SubElement(hand, "inertial", pos="0 0 0", mass=".3", diaginertia=".001 .001 .001")
        ET.SubElement(constraints, "weld", body1=anchor, body2=mount, solref=".004 1")
        for index, sign in enumerate((-1, 1)):
            fingertip = ET.SubElement(hand, "body", name=f"{arm}_{index}", pos=f"0 {sign * .059} 0")
            joint = f"{arm}_pad_{index}"
            ET.SubElement(fingertip, "joint", name=joint, type="slide", axis=f"0 {-sign} 0",
                          limited="true", range="0 .055", damping="8", armature=".005")
            ET.SubElement(fingertip, "geom", name=joint, type="box", size=".014 .003 .008", mass=".025",
                          friction="3 .08 .004", rgba=".21 .23 .22 1")
            for feature in ("mug_body", "handle_upper", "handle_outer", "handle_lower"):
                ET.SubElement(contacts, "pair", geom1=joint, geom2=feature, condim="4",
                              friction="3 3 .08 .004 .004", solref=".003 1", solimp=".99 .999 .001")
            ET.SubElement(actuators, "position", joint=joint, kp="750", ctrllimited="true",
                          ctrlrange="0 .055", forcelimited="true", forcerange="-18 18")
    return ET.tostring(root, encoding="unicode")


class Table:
    def __init__(self, case):
        self.model = mujoco.MjModel.from_xml_string(scene_xml(case))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.joints = {arm: np.array(q) for arm, q in HOME.items()}
        self.step_count = 0
        self.observation = None
        self.sync_kinematics(self.joints)
        for arm in kin.ARMS:
            index = self.model.body(f"{arm}_anchor").mocapid[0]
            self.data.joint(f"{arm}_hand").qpos[:] = np.r_[self.data.mocap_pos[index],
                                                           self.data.mocap_quat[index]]
        mujoco.mj_step(self.model, self.data, nstep=200)

    def sync_kinematics(self, joints):
        views = [sight.head_view()]
        for arm, q in joints.items():
            flange = kin.fk(arm, q)
            quaternion = kin.quat_wxyz(flange[:3, :3])
            mocap_id = self.model.body(f"{arm}_anchor").mocapid[0]
            self.data.mocap_pos[mocap_id] = kin.tcp(flange)
            self.data.mocap_quat[mocap_id] = quaternion
            views.append(sight.wrist_view([*flange[:3, 3], *quaternion]))
        for i, view in enumerate(views):
            self.model.cam_pos[i] = view.pos
            self.model.cam_quat[i] = kin.quat_wxyz(view.rot)
            self.model.cam_fovy[i] = math.degrees(2 * math.atan(240 / view.fy))

    def get_status(self):
        return {"step": self.step_count, "step_limit": 250}

    def step(self, action):
        goals = {arm: np.asarray(action[f"{arm}_arm_joint_state"]) for arm in kin.ARMS}
        self.data.ctrl[:] = np.repeat([.055 * (1 - action[f"{arm}_ee_joint_state"][0])
                                       for arm in kin.ARMS], 2)
        for fraction in np.linspace(.05, 1., 20):
            self.sync_kinematics({arm: self.joints[arm] + fraction * (goals[arm] - self.joints[arm])
                                  for arm in kin.ARMS})
            mujoco.mj_step(self.model, self.data, nstep=2)
        self.joints = goals
        self.step_count += 1
        self.observation = None
        return {}, 0., False, {"status": self.get_status()}

    def get_obs(self):
        if self.observation is not None:
            return self.observation
        state = {}
        for arm, q in self.joints.items():
            flange = kin.fk(arm, q)
            jaw = sum(float(self.data.joint(f"{arm}_pad_{i}").qpos[0]) for i in range(2))
            state[f"{arm}_arm_joint_state"] = q.tolist()
            state[f"{arm}_ee_joint_state"] = [
                float(np.clip((.112 - jaw - tools.GRIP_ZERO_M) / tools.GRIP_SPAN_M, 0, 1))]
            state[f"{arm}_ee_pose"] = [*flange[:3, 3], *kin.quat_wxyz(flange[:3, :3])]
        vision = {}
        for camera in CAMERAS:
            self.renderer.update_scene(self.data, camera=camera)
            vision[camera] = {"color": self.renderer.render().copy()}
        self.observation = dict(vision=vision, state=state, instruction="Hang the red mug.")
        return self.observation


def color_masks(rgb):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    body = (red > 70) & (red > 1.65 * green) & (red > 1.65 * blue)
    handle = (green > 65) & (green > 1.65 * red) & (green > 1.65 * blue)
    return body, handle


class ColorSegmenter:
    def segment_all(self, rgb, **_):
        body, handle = color_masks(rgb)
        mask = body | handle
        return [SimpleNamespace(found=True, mask=mask, score=.99)] if mask.sum() > 20 else []


def main(out, case, yaw):
    table = Table(case)
    seg = ColorSegmenter()
    toolkit = native.NativeToolkit(table, seg, out, colour_only=True)
    robo = RobodojoOfficialColourRobot(native.NativeBackend(toolkit), primitives="no-vla")
    displayed = []
    kit = SimpleNamespace(robo=robo, workspace=out / "workspace", _globals={},
                          _displayed=displayed, _display=displayed.append)
    adapter = SimpleNamespace(kit=kit, groundings={"red": {"query": "red mug"}})

    def current_candidate(*_):
        body, handle = color_masks(robo.image("cam_head"))
        return {"camera": "cam_head", "source_step": robo.state().step}, None, body | handle, None

    adapter._current_candidate = current_candidate
    adapter.locate_candidate = lambda *_: SimpleNamespace(center_xyz=START + [0, 0, .05],
                                                          top_z=START[2] + .08)
    mug_staging.install(adapter, ObservationPhases(kit), restage=True)
    prior = color_masks(robo.image("cam_left_wrist"))[1].sum()
    grasp_points = (START + [0, .05, .05], START + [.035, .058, .055])
    view = robo.inspect_mug([p.tolist() for p in grasp_points], arm="right", phase="grasp", restore=False)
    after = int(color_masks(displayed[-1])[1].sum()) if displayed else 0
    restored = robo.restore_mug_view() if view["status"] == "observed" else None
    stage = robo.stage_mug("red", 1, arm="right", body_xyz=(START + [0., 0., .05]).tolist(),
                           body_yaw=0., pad_xy=PAD.tolist(), pad_yaw=yaw)
    pose = table.data.joint("mug").qpos.copy()
    rotation = kin.rot_from_quat(pose[3:])
    measured_yaw = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    score = {"initial_wrist_handle_pixels": int(prior), "active_wrist_handle_pixels": after,
             "pad_xy_error_mm": float(1000 * np.linalg.norm(pose[:2] - PAD)),
             "mug_yaw_deg": measured_yaw, "upright_cosine": float(rotation[2, 2]),
             "native_steps_through_staging": table.step_count}
    # Score physical placement separately from the RGB-based receipt.
    score["upright_at_pad"] = bool(score["pad_xy_error_mm"] < 15 and rotation[2, 2] > .95
                                   and abs(pose[2] - kin.TABLE_Z) < .008)
    regrasp = None
    if stage["status"] == "staged":
        # A fixture-known nominal handle offset, transformed by the commanded
        # staging rotation. The controller never reads the scored mug pose.
        angle = math.radians(yaw)
        handle = np.r_[PAD + .052 * np.array([-math.sin(angle), math.cos(angle)]), kin.TABLE_Z + .047]
        angles = (90., yaw, 0.)
        above = handle + [0., 0., .085]
        grasp_points = (handle, handle + [.03, .0, .005])
        view_again = robo.inspect_mug([p.tolist() for p in grasp_points], arm="right", phase="grasp")
        line = [(above, angles, "auto"), (handle, angles, "line"),
                (handle + [0., 0., .065], angles, "line")]
        regrasp = {"view": view_again["status"], "status": "approach_failed"}
        if mug_staging.command(robo, "right", line[0], -1) and mug_staging.command(robo, "right", line[1], -1):
            grip = robo.set_gripper("right", 1)
            if mug_staging.command(robo, "right", line[2], 1):
                regrasp.update(status="lift_executed", holding=grip.holding,
                               target_lift_mm=float(1e3 * (table.data.joint("mug").qpos[2] - pose[2])))
                alignment = handle + [0., .075, .065]
                if mug_staging.command(robo, "right", (alignment, angles, "line"), 1):
                    hook = [.08, .067, .94]
                    regrasp["hang_view"] = robo.inspect_mug(
                        [(alignment + [0., 0., -.012]).tolist(), hook], arm="right", phase="hang")["status"]
    score["native_steps"] = table.step_count
    report = dict(case=case, view=view, restored=restored, stage=stage, physical=score, regrasp=regrasp)
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(case=case, view=view["status"], stage=stage["status"], regrasp=regrasp, **score), indent=2))
    table.renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=("open", "blocked"), default="blocked")
    parser.add_argument("--yaw", type=float, default=65.)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    main(args.out, args.case, args.yaw)
