from collections import Counter
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean.adaptive_perception import AdaptivePerception, Options
from pyrualean.geometry_program import Value, run_program, validate_output, verify_correspondences
from pyrualean.grasp_proposals import diverse, tcp_pose
from pyrualean.hosts.robodojo_sight import View


def sample():
    k = [[300, 0, 50], [0, 300, 50], [0, 0, 1]]
    frames = {}
    for name, x in (("head", -.065), ("wrist", .065)):
        pose = np.eye(4)
        pose[:3, 3] = [x, 0., 1.3]
        frames[name] = dict(view=View(k, pose, (100, 100)), mask=np.ones((100, 100), bool),
                            robot=np.zeros((100, 100), bool), frame_id=0, mask_id=len(frames))
    measurement = dict(found=True, center_xyz=[0., 0., .805], top_z=.83, support="table",
                       length_m=.09, width_m=.07, height_m=.05, error_estimate_mm=2.)
    return dict(scope=["test-ep", "1", 1], frames=frames, measurement=measurement, anchors=[])


def branch_program():
    return dict(schema=1, steps=[dict(id="a", op="anchors"),
        dict(id="good", op="enough", inputs=["a"], minimum=6),
        dict(id="fallback", op="outline", unless="good"),
        dict(id="support", op="choose", inputs=["good", "a", "fallback"]),
        dict(id="box", op="bounds", inputs=["support"])], outputs={"region_3d": "box"})


def test_graph_branches_on_observation_and_rejects_forged_evidence():
    frozen = sample()
    program = branch_program()
    coarse = run_program(program, frozen, ["region_3d"], deadline=monotonic()+3)
    assert coarse["status"] == "OK"
    assert coarse["fields"]["region_3d"]["grade"] == "COARSE_VISUAL_HULL"
    frozen["anchors"] = [dict(xyz_m=[x, y, .819]) for x in [-.03, 0., .03] for y in [-.02, .02]]
    material = run_program(program, frozen, ["region_3d"], deadline=monotonic()+3)
    assert material["fields"]["region_3d"]["grade"] == "OBSERVED_LOCAL"
    assert material["trace"][2]["status"] == "unavailable"
    forged = Value("bounds", [[0., 0., 0.], [1., 1., 1.]], (0, 1, 2, 3), "anchors")
    assert validate_output("region_3d", forged, np.array([p["xyz_m"] for p in frozen["anchors"]]), None) is None
    forged = Value("bounds", forged.data, (0, 0, 1, 2), "anchors")
    assert validate_output("region_3d", forged, np.array([p["xyz_m"] for p in frozen["anchors"]]), None) is None
    program["steps"][-1]["executable"] = True
    blocked = run_program(program, frozen, ["region_3d"], deadline=monotonic()+3)
    assert blocked["status"] == "REJECTED" and not blocked["fields"]


@pytest.mark.parametrize("op", ["move_to", "read_file", "network", "oracle", "loop", "import"])
def test_unsafe_geometry_ops_are_outside_the_graph_language(op):
    report = run_program(dict(schema=1, steps=[dict(id="bad", op=op)], outputs={"region_3d": "bad"}),
                         sample(), ["region_3d"], deadline=monotonic()+3)
    assert report["reason"] == "unregistered_operation"
    assert report["trace"] == []


def test_program_deadline_stops_work_before_first_node():
    result = run_program(branch_program(), sample(), ["region_3d"], deadline=monotonic()-1)
    assert result["status"] == "TIMEOUT"
    assert not result["fields"] and not result["trace"]


def test_triangulation_rechecks_source_pixels_and_world_scale():
    data = sample()
    xyz = [.004, .009, .816]
    a, b = [frame["view"].project(np.array(xyz)) for frame in data["frames"].values()]
    matches = [dict(cameras=["head", "wrist"], source_rc=a[:2], target_rc=b[:2], xyz_m=[5., 6., 7.])]
    points = verify_correspondences(data["frames"], matches+matches, data["measurement"], .765)
    assert len(points) == 1
    assert points[0]["xyz_m"] == pytest.approx(xyz)
    data["frames"]["wrist"]["robot"][:] = True
    assert verify_correspondences(data["frames"], matches, data["measurement"], .765) == []


def adaptive(**options):
    clock = dict(step=0)
    primitives = SimpleNamespace(env=SimpleNamespace(get_status=lambda: dict(clock)))
    state = SimpleNamespace(truncated=False)
    robo = SimpleNamespace(_stateful=lambda *_: None, state=lambda *_: state)
    sdk = SimpleNamespace(robo=robo)
    log = []
    provider = SimpleNamespace(primitives=primitives, host=SimpleNamespace(rig=SimpleNamespace(table_z=.765)))
    controller = AdaptivePerception(sdk, provider, Options.parse(options), log.append)
    for identity in ("1", "2"):
        snapshot = sample()
        controller.state.adaptive_observation(identity, snapshot["measurement"], snapshot["frames"], object(), 0)
    return controller, clock, log


def test_non_grasp_position_relation_and_unknown_fields_share_object_state():
    controller, _, log = adaptive(online=True, active_view=False)
    main = controller.task_geometry("1", required_fields=("position", "relative_position"),
                                    reference_instance_ids=("2",))
    assert main["status"] == "OK"
    assert main["dependency_versions"] == {"1": 1, "2": 1}
    assert controller.counters == Counter()
    assert controller.task_geometry("1", required_fields=("fake_field",))["reason"] == "unsupported_field"
    controller.state.adaptive_invalidate(identity="2", reason="contact")
    assert controller.task_geometry("1", required_fields=("relative_position",),
                                    reference_instance_ids=("2",))["status"] == "STATE_STALE"
    assert not any(event["kind"] in ("gaph_roma", "gaph_geometry_program") for event in log)


def test_online_request_retry_stays_in_same_episode_and_commits_only_checked_evidence():
    controller, _, log = adaptive(online=True, active_view=False)
    result = controller.task_geometry("1", required_fields=("region_3d",), operation_id="act")
    assert result["status"] == "NEED_GEOMETRY_PROGRAM"
    assert controller.task_geometry("1", required_fields=("region_3d",))["request_id"] == result["request_id"]
    old_id = result["request_id"]
    program = branch_program()
    rejected = controller.run_geometry_program(old_id, {**program, "schema": 2})
    assert rejected["status"] == "PROGRAM_REJECTED"
    assert controller.record("1")["version"] == 1
    result = controller.run_geometry_program(old_id, program)
    assert result["status"] == "OK"
    assert result["query_result"]["fields"]["region_3d"]["grade"] == "COARSE_VISUAL_HULL"
    assert controller.record("1")["version"] == 2
    assert controller.run_geometry_program(old_id, program)["status"] == "STATE_STALE"
    assert sum(event["kind"] == "gaph_geometry_program" for event in log) == 1


def test_contact_invalidates_pending_online_request_and_grasp_candidate():
    controller, _, _ = adaptive(online=True, active_view=False)
    pending = controller.task_geometry("1", required_fields=("region_3d",))
    controller.candidates["pose"] = dict(instance_id="1", arm="left", state_version=1)
    controller.invalidate("external_contact")
    assert controller.grasp_motion("pose", "pregrasp")["status"] == "STATE_STALE"
    assert controller.run_geometry_program(pending["request_id"], branch_program())["status"] == "STATE_STALE"


def test_disabling_reuse_does_not_reuse_stale_candidates():
    controller, clock, _ = adaptive(reuse=False)
    clock["step"] = 4
    controller.provider.remeasure = lambda _identity: dict(error="backend unavailable")
    assert controller.task_geometry("1")["status"] == "BACKEND_ERROR"


def test_tool_axis_and_diversity_use_native_tcp_frame():
    contact = tcp_pose([.03, .02, .80], [90., 0., 0.])
    assert np.linalg.det(contact[:3, :3]) == pytest.approx(1.)
    assert contact[:3, 0].tolist() == pytest.approx([0., 0., -1.])
    first = dict(candidate_id="a", arm="left", pose_world_tcp=contact)
    duplicate = {**first, "candidate_id": "b"}
    other = {**first, "candidate_id": "c", "arm": "right"}
    assert [entry["candidate_id"] for entry in diverse([first, duplicate, other], 5, {})] == ["a", "c"]


def test_shared_segmenter_single_call_and_no_cross_frame_reuse():
    pytest.importorskip("hexashell")
    from pyrualean.hosts.hexashell_perception import SharedMasks

    clock, calls = {"step": 0}, []
    service = SimpleNamespace(segment=lambda _image, **options: calls.append(options) or
                              [SimpleNamespace(score=.7)])
    image = np.zeros((3, 3, 3), np.uint8)
    cache = SharedMasks(service, lambda: clock["step"], lambda _event: None, 4)
    assert len(cache.segment(image, text="blue  box", min_score=.2)) == 1
    assert not cache.segment(image, text="blue box", min_score=.8)
    assert len(calls) == 1
    clock["step"] += 1
    assert len(cache.segment(image, text="blue box", min_score=.2)) == 1
    assert len(calls) == 2


def test_recipe_reuse_executes_validated_graph_without_online_turn(tmp_path):
    import json
    from pyrualean.geometry_program import program_hash

    graph = branch_program()
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(dict(schema=1, recipes=[dict(id="frozen", fields=["region_3d"], min_views=2,
        program=graph, program_hash=program_hash(graph))])))
    controller, _, log = adaptive(recipes=True, online=True, active_view=False, registry=str(path))
    response = controller.task_geometry("1", required_fields=("region_3d",))
    assert response["status"] == "OK"
    assert controller.pick("1")["recipe"] == 1
    assert controller.counters["online_trigger"] == 0
    assert controller.planner_budget() is None
    assert [e["layer"] for e in log if e["kind"] == "gaph_geometry_program"] == ["L1"]
    assert json.loads(path.read_text())["recipes"][0]["program_hash"] == program_hash(graph)


def test_view_ticket_consumes_budget_once_and_requires_a_new_capture(monkeypatch):
    from pyrualean import adaptive_perception as ap

    controller, clock, _ = adaptive(max_view_pick=1)
    provider = controller.provider
    provider.targeted_view = lambda *_args, **_kwargs: dict(arm="left", xyz=[0., 0., 1.], pitch=60., yaw=0., roll=0.)
    provider.grasp_clearance = lambda *_: object()
    monkeypatch.setattr(ap, "native_leg", lambda *_: ("line", None))
    controller.robo.state = lambda *_: SimpleNamespace(arm=lambda _: SimpleNamespace(tcp_pos=[0., .1, 1.]))
    state = controller.record("1")
    request = controller.request("1")
    ticket = controller.suggest_view(request, state, {"local_surface"})
    assert controller.suggest_view(request, state, {"local_surface"}) == ticket
    assert controller.pick("1")["view"] == 1
    key = ticket["view_request_id"]
    assert controller.fulfill_view(request, key)["status"] == "STATE_STALE"
    clock["step"] += 1
    assert controller.suggest_view(request, state, {"local_surface"}) is None
    assert controller.move_grasp_view(key)["status"] == "STATE_STALE"
