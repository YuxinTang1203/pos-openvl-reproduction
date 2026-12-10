from collections import Counter
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean.adaptive_perception import AdaptivePerception, Options, install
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


def test_program_requests_view_only_when_its_predicate_and_validation_find_a_gap(monkeypatch):
    graph = dict(schema=1, steps=[dict(id="a", op="anchors"),
        dict(id="enough_points", op="enough", inputs=["a"], minimum=6),
        dict(id="box", op="bounds", inputs=["a"], when="enough_points")],
        outputs={"region_3d": "box"}, request_view_unless="enough_points")
    data = sample()
    requested = ["region_3d"]
    result = run_program(graph, data, requested, deadline=monotonic()+3)
    assert result["status"] == "NEED_VIEW" and result["missing_fields"] == requested
    usable_outline = {**branch_program(), "request_view_unless": "good"}
    assert run_program(usable_outline, data, requested, deadline=monotonic()+3)["status"] == "OK"
    invalid = {**graph, "request_view_unless": "a"}
    assert run_program(invalid, data, requested, deadline=monotonic()+3)["status"] == "REJECTED"

    controller, _, _ = adaptive(online=True)
    calls = []
    def suggest(_request, _record, missing):
        calls.append(missing)
        controller.view_requests["wrist"] = {}
        return dict(view_request_id="wrist")
    monkeypatch.setattr(controller, "suggest_view", suggest)
    pending = controller.task_geometry("1", required_fields=requested)
    assert pending["status"] == "NEED_GEOMETRY_PROGRAM" and not calls
    returned = controller.run_geometry_program(pending["request_id"], graph)
    assert returned["status"] == "NEED_VIEW" and returned["view_suggestion"]["view_request_id"] == "wrist"
    assert calls == [{"region_3d"}] and controller.record("1")["version"] == 1
    assert controller.run_geometry_program(pending["request_id"], graph)["status"] == "STATE_STALE"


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
    assert controller.task_geometry("1", required_fields=("relative_position",))["reason"] == "reference_instance_required"
    position = controller.task_geometry("1", reference_instance_ids=("2",))
    assert position["dependency_versions"] == {"1": 1}
    controller.state.adaptive_invalidate(identity="2", reason="contact")
    assert controller.task_geometry("1", required_fields=("relative_position",),
                                    reference_instance_ids=("2",))["status"] == "STATE_STALE"
    assert not any(event["kind"] in ("gaph_roma", "gaph_geometry_program") for event in log)


def test_online_request_retry_stays_in_same_episode_and_commits_only_checked_evidence():
    controller, _, log = adaptive(online=True, active_view=False)
    result = controller.task_geometry("1", required_fields=("region_3d",), operation_id="act")
    assert result["status"] == "NEED_GEOMETRY_PROGRAM"
    assert result["available_point_sources"] == ["outline"]
    assert result["submission_tool"] == "robo.run_geometry_program(request_id, program)"
    assert controller.task_geometry("1", required_fields=("region_3d",),
                                    operation_id="act")["request_id"] == result["request_id"]
    other = controller.task_geometry("1", required_fields=("region_3d",), operation_id="unrelated")
    assert other["status"] == "BUDGET_EXHAUSTED"
    assert other["operation_id"] == "unrelated" and other["request_id"] != result["request_id"]
    old_id = result["request_id"]
    program = branch_program()
    rejected = controller.run_geometry_program(old_id, {**program, "schema": 2})
    assert rejected["status"] == "PROGRAM_REJECTED"
    assert any(event["kind"] == "gaph_program_rejected" and event["request_id"] == old_id for event in log)
    assert controller.record("1")["version"] == 1
    result = controller.run_geometry_program(old_id, program)
    assert result["status"] == "OK"
    assert result["query_result"]["layer"] == "L2"
    assert result["query_result"]["fields"]["region_3d"]["layer"] == "L2"
    assert result["query_result"]["fields"]["region_3d"]["grade"] == "COARSE_VISUAL_HULL"
    assert controller.record("1")["version"] == 2
    assert controller.run_geometry_program(old_id, program)["status"] == "STATE_STALE"
    assert sum(event["kind"] == "gaph_geometry_program" for event in log) == 1


@pytest.mark.parametrize("online", [False, True])
def test_geometry_submission_uses_both_cell_names_only_in_online_profiles(online):
    robo = SimpleNamespace(_stateful=lambda *_: None)
    kit = SimpleNamespace(robo=robo, _globals={})
    harness = SimpleNamespace(prompt=lambda: "", after_tool=lambda *_: None, provenance={})
    provider = SimpleNamespace(primitives=SimpleNamespace(env=SimpleNamespace(get_status=lambda: {"step": 0})),
                               log=lambda _: None, enable_adaptive=lambda _: None)
    controller = install(kit, harness, provider, Options.parse({"online": online}))
    assert hasattr(robo, "run_geometry_program") == online
    assert ("run_geometry_program" in kit._globals) == online
    if online:
        assert robo.run_geometry_program == kit._globals["run_geometry_program"] == controller.run_geometry_program
        assert kit.robo.run_geometry_program("missing", {})["status"] == "PROGRAM_REJECTED"


def test_main_agent_geometry_turn_uses_pending_fields_without_expanding_budget():
    controller, _, _ = adaptive(online=True, active_view=False, local=False)
    controller.runtime_limits(lambda: 100., 150.)
    request = controller.task_geometry("1", required_fields=["contact_center"])
    cap, context = controller.planner_budget()
    assert cap == 30 and request["request_id"] in context and "contact_center" in context
    assert controller.planner_budget() is None
    assert controller.pick("1")["repair_call"] == 1
    request = controller.task_geometry("2", required_fields=["contact_center"])
    controller.invalidate("external_contact", identity="2")
    assert request["status"] == "NEED_GEOMETRY_PROGRAM" and controller.planner_budget() is None
    assert not controller.pick("2")["repair_call"]


@pytest.mark.parametrize("layer", ["L1", "L2"])
def test_missed_contact_recovery_revises_against_native_checks(monkeypatch, layer):
    from pyrualean import geometry_program as geometry
    from pyrualean.hosts import robodojo_tools

    controller, clock, _ = adaptive(local=False, online=True, active_view=False)
    record = controller.record("1")
    record["reference"] = SimpleNamespace(center=[0., 0., .805], top_z=.83)
    clock["step"] = 2
    record["source_step"] = 2
    failed = dict(candidate_id="missed", arm="left", failed_step=1, contact_xyz=[0., 0., .805])
    controller.contact_failures["1"] = failed
    controller.robo.state = lambda *_: SimpleNamespace(truncated=False, arm=lambda _: SimpleNamespace(joints=[0.]))
    opened = False
    controller.provider.host.driver = SimpleNamespace(squeezing=lambda _: not opened)
    assert controller.proposals("1", recover_from="other")["reason"] == "no_matching_coarse_contact_failure"
    assert controller.proposals("1", recover_from="missed")["reason"] == "open_failed_gripper_before_recovery"
    opened = True
    record["source_step"] = 1
    assert controller.proposals("1", recover_from="missed")["reason"] == "fresh_post_contact_observation_required"
    record["source_step"] = 2

    points = np.array([[x, y, .805] for x in np.linspace(-.06, .06, 13) for y in (-.006, 0., .006)])
    monkeypatch.setattr(geometry, "outline_points", lambda _: points)
    opening = dict(jaw_clearance_m=.012, required_clearance_m=.002, sweep_clearance_m=.02)

    def fit(pose):
        return {"reason": "target_does_not_fit_open_jaws"} if pose[0, 3] < -.015 else opening

    controller.provider.grasp_clearance = lambda *_: SimpleNamespace(
        target=True, rig=controller.provider.host.rig, contact_offsets=lambda _: [(0., 0.)],
        table_clear_contact_z=lambda _: .77, contact_clearance=fit, path_clearance=lambda *_, **__: opening)
    monkeypatch.setattr(robodojo_tools, "_plan", lambda _arm, _state, _goal, path, _starts:
                        ([[.1]], path, None, None))

    def graph(interval):
        return dict(schema=1, steps=[dict(id="h", op="outline"), dict(id="d", op="axis", inputs=["h"]),
            dict(id="s", op="slice_axis", inputs=["h", "d"], interval=interval),
            dict(id="c", op="contact_center", inputs=["s"])], outputs={"contact_center": "c"})

    del controller.contact_failures["1"]
    assert controller.proposals("1")["status"] == "OK"
    controller.contact_failures["1"] = failed
    if layer == "L1":
        controller.registry = (dict(id="recovery-fixture", min_views=2, program=graph([.66, 1.])),)
        response = controller.proposals("1", top_k=1)
        assert response["status"] == "OK" and response["layer"] == "L1"
        candidate, = response["candidates"]
        assert candidate["layer"] == "L1" and candidate["checks"]["native_path"] == "PASS"
        assert controller.pick("1")["recipe"] == 1 and controller.counters["online_trigger"] == 0
        return

    pending = controller.proposals("1", top_k=1)
    assert pending["status"] == "NEED_GEOMETRY_PROGRAM" and pending["failed_contact"] == failed
    assert pending["program_fields"] == ["contact_center"]
    rejected = controller.run_geometry_program(pending["request_id"], graph([0., .33]))
    assert rejected["status"] == "PROGRAM_REJECTED" and not rejected["fields"]
    assert rejected["contact_precheck"]["rejected"] == {"target_does_not_fit_open_jaws": 16}
    assert record["version"] == 1 and "derived" not in record
    chosen = controller.run_geometry_program(pending["request_id"], graph([.66, 1.]))
    assert chosen["status"] == "OK"
    evidence = chosen["fields"]["contact_center"]
    assert evidence["grade"] == "COARSE_VISUAL_HULL"
    candidate, = chosen["query_result"]["candidates"]
    assert chosen["query_result"]["layer"] == candidate["layer"] == "L2"
    assert candidate["geometry_source"] == "hexashell+agp" and candidate["checks"]["native_path"] == "PASS"
    assert candidate["contact_xyz"][0] > .015
    assert evidence["evidence_id"] in controller.candidates[candidate["candidate_id"]]["evidence_refs"]
    assert controller.pick("1")["online_trigger"] == 1 and controller.pick("1")["submissions"] == 2


def test_opening_failed_gripper_dispatches_recovery_without_a_second_agent_call():
    controller, clock, events = adaptive(local=False, online=True, active_view=False)
    controller.robo.OPEN = -1
    controller.contact_failures["1"] = dict(candidate_id="failed", arm="right", failed_step=0,
                                            contact_xyz=[0., 0., .805])
    controller.invalidate("gripper_close", identity="1", attachment="UNKNOWN", attachment_arm="right")
    controller.motion = lambda *_: clock.update(step=1)
    controller.provider.host.driver = SimpleNamespace(squeezing=lambda _: False)

    def remeasure(identity):
        packet = sample()
        controller.state.adaptive_observation(identity, packet["measurement"], packet["frames"], object(), clock["step"])
        return packet["measurement"]

    controller.provider.remeasure = remeasure
    controller.sample = lambda *_: dict(status="NO_FEASIBLE_GRASP", missing=[], feasible=[], deferred=[],
        diagnostics=[], raw_samples=0, expensive_checks=0, rejection_summary={})
    controller.robo._stateful("grip", {"arm": "right", "gripper": controller.robo.OPEN}, None)
    controller.resume_released_recoveries()
    controller.resume_released_recoveries()

    resumed, = [e for e in events if e["kind"] == "gaph_recovery_resumed"]
    assert resumed["status"] == "NEED_GEOMETRY_PROGRAM"
    assert resumed["failed_candidate_id"] == "failed"
    assert controller.planner_budget() is not None
    assert controller.pick("1")["online_trigger"] == 1 and controller.pick("1")["submissions"] == 0


def test_recovery_view_refresh_resumes_original_contact_request(monkeypatch):
    from pyrualean import adaptive_perception as ap

    controller, clock, _ = adaptive(local=False, online=True)
    controller.robo.OPEN = -1
    controller.robo.state = lambda *_: SimpleNamespace(
        truncated=False, arm=lambda _: SimpleNamespace(tcp_pos=[0., 0., 1.]))
    controller.provider.host.driver = SimpleNamespace(squeezing=lambda _: False)
    controller.provider.targeted_view = lambda *_, **__: dict(
        arm="left", xyz=[0., 0., 1.], pitch=60., yaw=0., roll=0.)
    controller.provider.grasp_clearance = lambda *_: object()
    monkeypatch.setattr(ap, "native_leg", lambda *_: ("line", None))
    record = controller.record("1")
    record["source_step"] = clock["step"] = 1
    controller.contact_failures["1"] = dict(candidate_id="failed", arm="right", failed_step=0,
                                            contact_xyz=[0., 0., .805])

    def select(*_):
        missing = ["consistent_outline"] if clock["step"] == 1 else []
        return dict(status="INSUFFICIENT_GEOMETRY" if missing else "NO_FEASIBLE_GRASP", missing=missing,
                    feasible=[], deferred=[], diagnostics=[], raw_samples=0, expensive_checks=0, rejection_summary={})

    def move(*_):
        clock["step"] += 1
        return {"status": "OK"}

    def remeasure(identity):
        packet = sample()
        controller.state.adaptive_observation(identity, packet["measurement"], packet["frames"], object(), clock["step"])
        return packet["measurement"]

    controller.sample, controller.move_leg = select, move
    controller.provider.remeasure = remeasure
    first = controller.proposals("1", operation_id="recover")
    assert first["status"] == "NEED_VIEW"
    view_id = first["view_suggestion"]["view_request_id"]
    assert controller.move_grasp_view(view_id)["status"] == "OK"
    outcome = controller.refresh("1", view_request_id=view_id)
    assert outcome["fulfilled"]
    assert outcome["query_result"]["status"] == "NEED_GEOMETRY_PROGRAM"
    assert outcome["query_result"]["failed_contact"]["candidate_id"] == "failed"
    assert outcome["query_result"]["operation_id"] == "recover"


def test_recovery_accepts_alternative_evidenced_closing_axis():
    baseline = dict(contact_xyz=[0., 0., .8], angles_deg=[90., 0., 0.])
    near = dict(**(baseline | {"angles_deg": [90., 4., 0.]}), geometry_axis_evidence_id="near")
    alternative = dict(**(baseline | {"angles_deg": [90., 30., 0.]}), geometry_axis_evidence_id="different")
    unobserved = baseline | {"angles_deg": [90., 30., 0.]}
    assert AdaptivePerception.contact_alternatives(
        dict(feasible=[near, alternative, unobserved], deferred=[]), baseline) == [alternative]


@pytest.mark.parametrize(("support_top", "program_height"), [(.798, None), (.804, .8)])
def test_program_contact_never_raises_above_observed_support(support_top, program_height):
    from pyrualean.hosts.robodojo_tools import preview_grasp_path

    state = SimpleNamespace(arm=lambda _: SimpleNamespace(joints=[0.]))
    clearance = SimpleNamespace(contact_offsets=lambda _: [(0., 0.)], table_clear_contact_z=lambda _: .8,
                                contact_clearance=lambda _: {})
    result = preview_grasp_path(state, state, [0., 0., .81], arms=("left",), angles=(90., 0., 0.),
                                clearance=clearance, approach_m=.05, max_raw=16, max_plans=0,
                                program_contact=[.02, 0., .79], program_contact_max_z=support_top)
    heights = {c["contact_xyz"][2] for c in result["deferred"] if c.get("uses_geometry_contact")}
    assert heights == (set() if program_height is None else {program_height})


@pytest.mark.parametrize("low_margin", [False, True])
def test_normal_grasp_query_only_refines_a_real_contact_gap(monkeypatch, low_margin):
    from pyrualean import geometry_program
    from pyrualean.hosts import robodojo_tools

    controller, _, log = adaptive(local=False, online=True, active_view=False)
    record = controller.record("1")
    record["reference"] = SimpleNamespace(center=[0., 0., .805], top_z=.83)
    controller.robo.state = lambda *_: SimpleNamespace(truncated=False, arm=lambda _: SimpleNamespace(joints=[0.]))
    controller.provider.host.driver = SimpleNamespace(squeezing=lambda _: False)
    opening = dict(jaw_clearance_m=.012, required_clearance_m=.002,
                   sweep_clearance_m=.003 if low_margin else .012)
    controller.provider.grasp_clearance = lambda *_: SimpleNamespace(
        target=True, rig=controller.provider.host.rig, contact_offsets=lambda _: [(0., 0.)],
        table_clear_contact_z=lambda _: .77, contact_clearance=lambda _: opening, path_clearance=lambda *_, **__: opening)
    monkeypatch.setattr(robodojo_tools, "_plan", lambda _arm, _state, _goal, path, _starts:
                        ([[.1]], path, None, None))
    monkeypatch.setattr(geometry_program, "outline_points", lambda _: np.array(
        [[x, y, .805] for x in np.linspace(.02, .06, 9) for y in (-.006, 0., .006)]))

    query = controller.proposals("1")
    if not low_margin:
        assert query["status"] == "OK" and query["candidates"]
        assert not any(e["kind"] == "gaph_pregrasp_geometry_gap" for e in log)
        return

    assert query["status"] == "NEED_GEOMETRY_PROGRAM"
    assert query["program_fields"] == ["contact_center"]
    assert query["candidates"] == [] and query["fallback_candidates"]
    graph = dict(schema=1, steps=[dict(id="outline", op="outline"),
                                  dict(id="center", op="contact_center", inputs=["outline"])],
                 outputs={"contact_center": "center"})
    report = controller.run_geometry_program(query["request_id"], graph)
    assert report["status"] == "OK" and report["query_result"]["status"] == "OK"
    evidence_id = report["fields"]["contact_center"]["evidence_id"]
    assert any(evidence_id in controller.candidates[item["candidate_id"]]["evidence_refs"]
               for item in report["query_result"]["candidates"])
    assert controller.pick("1")["online_trigger"] == 1


@pytest.mark.parametrize("held_after_lift", [False, True, None])
def test_short_lift_loss_can_request_fresh_geometry_without_allowing_transport(monkeypatch, held_after_lift):
    from pyrualean import adaptive_perception as ap

    controller, clock, events = adaptive(local=False, online=True, active_view=False)
    clock["step"] = 10
    controller.invalidate("gripper_close", identity="1", attachment="UNKNOWN")
    candidate = dict(candidate_id="pose", instance_id="1", arm="right", geometry_grade="COARSE_HYPOTHESIS",
                     contact_xyz=[0., 0., .805], angles_deg=[75., 0., 0.])
    controller.pending_lift["right"] = dict(
        candidate_id="pose", candidate=candidate, identity="1", target=object(), start=object(),
        holding=True, lift=True, step=10, verified=False, frames=[], closure_frame=-1)
    controller.robo.OPEN, controller.robo.KEEP = -1, 0
    controller.robo.state = lambda *_: SimpleNamespace(truncated=False, arm=lambda _: object())
    readings = dict(status="unknown", close_holding=True, postlift_holding=held_after_lift,
                    postlift_opening=0. if held_after_lift is False else None)
    monkeypatch.setattr(ap, "verify_bound_short_lift", lambda *_: dict(readings))
    opened = False
    controller.provider.host.driver = SimpleNamespace(squeezing=lambda _: not opened)

    result = controller.verify("right")
    with pytest.raises(ValueError, match="short lift"):
        controller.robo._stateful("move_pose", {"arm": "right", "gripper": controller.robo.KEEP}, None)
    if held_after_lift is not False:
        assert "recovery" not in result and not controller.contact_failures
        return

    assert result["status"] == "unknown" and result["reason"] == "lost_holding_after_short_lift"
    assert result["recovery"]["recover_from"] == "pose"
    assert controller.verify("right") == result
    assert sum(e["kind"] == "gaph_lift_verification" for e in events) == 1
    assert controller.proposals("1", recover_from="pose")["reason"] == "open_failed_gripper_before_recovery"

    def open_gripper(*_):
        nonlocal opened
        opened = True
        clock["step"] += 1

    def remeasure(identity):
        snapshot = sample()
        controller.state.adaptive_observation(identity, snapshot["measurement"], snapshot["frames"],
                                              object(), clock["step"])
        return snapshot["measurement"]

    controller.motion = open_gripper
    controller.provider.remeasure = remeasure
    controller.robo._stateful("grip", {"arm": "right", "gripper": controller.robo.OPEN}, None)
    controller.sample = lambda *_: dict(status="NO_FEASIBLE_GRASP", feasible=[], deferred=[], missing=[],
                                        diagnostics=[], raw_samples=1, expensive_checks=0, rejection_summary={})
    pending = controller.proposals("1", recover_from="pose")
    assert pending["status"] == "NEED_GEOMETRY_PROGRAM"
    assert pending["program_fields"] == ["contact_center"]
    assert pending["failed_contact"]["observed_failure"] == result["reason"]
    assert pending["frame_step"] > pending["failed_contact"]["failed_step"]


def test_partial_graph_evidence_stays_available_for_judged_revision():
    controller, _, _ = adaptive(local=False, online=True, active_view=False)
    request = controller.task_geometry("1", required_fields=["region_3d", "surface_points"])
    first = controller.run_geometry_program(request["request_id"], branch_program())
    assert first["status"] == "PARTIAL"
    pending = controller.task_geometry("1", required_fields=["region_3d", "surface_points"])
    assert pending["request_id"] == request["request_id"]
    assert pending["fields"]["region_3d"]["evidence_id"] == first["fields"]["region_3d"]["evidence_id"]
    second = controller.run_geometry_program(request["request_id"], branch_program())
    assert second["status"] == "PROGRAM_REJECTED"
    assert controller.task_geometry("1", required_fields=["region_3d"])["status"] == "OK"


@pytest.mark.parametrize("improved", [None, "uncertainty", "parallax"])
def test_l2_view_continues_only_on_measured_gain_without_resetting_budget(monkeypatch, improved):
    from pyrualean import adaptive_perception as ap

    controller, clock, _ = adaptive(local=False, online=True)
    controller.provider.targeted_view = lambda *_, **__: dict(
        arm="left", xyz=[0., 0., 1.], pitch=60., yaw=0., roll=0.)
    controller.provider.grasp_clearance = lambda *_: object()
    controller.robo.state = lambda *_: SimpleNamespace(arm=lambda _: SimpleNamespace(tcp_pos=[.1, 0., 1.]))
    controller.robo.OPEN = -1
    monkeypatch.setattr(ap, "native_leg", lambda *_: ("line", None))

    def move(*_):
        clock["step"] += 1
        return {"status": "OK"}

    def remeasure(identity):
        snapshot = sample()
        if improved == "uncertainty":
            snapshot["measurement"]["error_estimate_mm"] = 1.
        elif improved == "parallax":
            record = snapshot["frames"]["wrist"]
            original = record["view"]
            pose = np.eye(4)
            pose[:3, 3] = [.16, 0., 1.3]
            theta = np.arctan2(.16, 1.3 - snapshot["measurement"]["center_xyz"][2])
            pose[:3, :3] = [[np.cos(theta), 0, np.sin(theta)], [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]]
            intrinsic = [[original.fx, 0, original.cx], [0, original.fy, original.cy], [0, 0, 1]]
            record["view"] = View(intrinsic, pose, original.shape)
        controller.state.adaptive_observation(identity, snapshot["measurement"], snapshot["frames"],
                                              object(), clock["step"])
        return snapshot["measurement"]

    controller.move_leg = move
    controller.provider.remeasure = remeasure
    first = controller.task_geometry("1", required_fields=["region_3d"])
    ask_view = dict(schema=1, steps=[
        dict(id="a", op="anchors"), dict(id="have_points", op="enough", inputs=["a"], minimum=6),
        dict(id="box", op="bounds", inputs=["a"], when="have_points")], outputs={"region_3d": "box"},
        request_view_unless="have_points")
    result = controller.run_geometry_program(first["request_id"], ask_view)
    assert result["status"] == "NEED_VIEW"
    ticket = result["view_suggestion"]["view_request_id"]
    assert controller.move_grasp_view(ticket)["status"] == "OK"
    gain = improved is not None
    assert controller.refresh("1", view_request_id=ticket)["information_gain"] == gain
    assert controller.run_geometry_program(first["request_id"], branch_program())["status"] == "STATE_STALE"
    second = controller.task_geometry("1", required_fields=["region_3d"])
    if gain:
        assert second["status"] == "NEED_GEOMETRY_PROGRAM" and second["continued_from"] == first["request_id"]
        assert second["submissions_remaining"] == 1 and second["request_id"] != first["request_id"]
        assert controller.run_geometry_program(second["request_id"], branch_program())["status"] == "OK"
    else:
        assert second["status"] == "BUDGET_EXHAUSTED"
    assert controller.pick("1")["online_trigger"] == 1
    assert controller.pick("1")["submissions"] == (2 if gain else 1)


def test_contact_invalidates_pending_online_request_and_grasp_candidate():
    controller, _, _ = adaptive(online=True, active_view=False)
    pending = controller.task_geometry("1", required_fields=("region_3d",))
    controller.candidates["pose"] = dict(instance_id="1", arm="left", state_version=1)
    controller.invalidate("external_contact")
    assert controller.grasp_motion("pose", "pregrasp")["status"] == "STATE_STALE"
    assert controller.run_geometry_program(pending["request_id"], branch_program())["status"] == "STATE_STALE"


@pytest.mark.parametrize(("sweep", "reason", "expected"), [
    (.02, None, "READY"),
    (None, None, "DIAGNOSTIC_ONLY"),
    (None, "finger_path_hits_table", "REJECTED"),
])
def test_deferred_candidate_requires_both_native_legs_and_current_dependencies(monkeypatch, sweep, reason, expected):
    from pyrualean.hosts import robodojo_tools

    controller, clock, log = adaptive(max_expensive_checks=1, max_raw_candidates=2)
    record = controller.record("1")
    record["reference"] = SimpleNamespace(center=[0., 0., .805], top_z=.83)
    controller.robo.state = lambda *_: SimpleNamespace(
        truncated=False, arm=lambda _: SimpleNamespace(joints=[0.]))
    controller.provider.host.driver = SimpleNamespace(squeezing=lambda _: False)
    dimensions = dict(jaw_clearance_m=.012, required_clearance_m=.002)
    clearance = SimpleNamespace(target=True, rig=controller.provider.host.rig,
        contact_offsets=lambda _: [(0., 0.)], table_clear_contact_z=lambda _: .77,
        contact_clearance=lambda _: dimensions, path_clearance=lambda *_, **__: {
            **dimensions, "sweep_clearance_m": sweep, "reason": reason})
    controller.provider.grasp_clearance = lambda *_: clearance

    planned = []

    def plan(_arm, _joints, _target, path, _starts):
        planned.append(path)
        if len(planned) == 1:
            return [], path, "out of reach", None
        return [[.1]], path, None, None

    monkeypatch.setattr(robodojo_tools, "_plan", plan)
    result = controller.proposals("1")
    assert result["status"] == "NEEDS_NATIVE_PRECHECK"
    assert result["candidate_diagnostics"][0]["candidate_status"] == "REJECTED"
    assert result["candidates"] == []
    candidate = result["pending_precheck_candidates"][0]
    key = candidate["candidate_id"]
    assert candidate["checks"]["native_path"] == "UNKNOWN" and not candidate["executable"]
    assert controller.grasp_motion(key, "pregrasp")["status"] == "NEEDS_NATIVE_PRECHECK"
    assert planned == ["auto"]

    precheck = controller.validate_candidate(key)
    assert planned == ["auto", "auto", "line"]
    assert precheck["candidate_status"] == expected
    assert precheck["executable"] == (expected == "READY")
    assert any(event["kind"] == "gaph_candidate_precheck" for event in log)
    if expected == "READY":
        ready = controller.proposals("1")
        assert ready["candidates"][0]["candidate_id"] == key
        assert ready["candidates"][0]["candidate_status"] == "READY"
        assert all(item["candidate_id"] != key for item in ready["pending_precheck_candidates"])
        clock["step"] += 1
        assert controller.validate_candidate(key)["status"] == "OK"
        assert planned[-2:] == ["auto", "line"]
    else:
        assert controller.grasp_motion(key, "pregrasp")["status"] == expected
    controller.invalidate("contact")
    assert controller.grasp_motion(key, "pregrasp")["status"] == "STATE_STALE"


def test_precheck_does_not_promote_candidate_after_state_change(monkeypatch):
    from pyrualean import adaptive_perception as ap

    controller, _, _ = adaptive()
    candidate = dict(instance_id="1", state_version=1, scene_revision=controller.scene_revision,
                     candidate_status="NEEDS_NATIVE_PRECHECK", executable=False, robot_revision=0)
    controller.candidates["pose"] = candidate

    def precheck(*_):
        controller.invalidate("contact")
        return "READY", {}

    monkeypatch.setattr(ap, "precheck_candidate", precheck)
    assert controller.validate_candidate("pose")["status"] == "STATE_STALE"
    assert candidate["candidate_status"] == "NEEDS_NATIVE_PRECHECK"
    assert not candidate["executable"]


@pytest.mark.parametrize("baseline_fits", [False, True])
def test_validated_program_axis_adds_checked_candidate_without_changing_clearance(monkeypatch, baseline_fits):
    from pyrualean import geometry_program as geometry
    from pyrualean.hosts import robodojo_tools

    controller, _, log = adaptive(local=False, online=True, active_view=False)
    record = controller.record("1")
    record["reference"] = SimpleNamespace(center=[0., 0., .805], top_z=.83)
    controller.robo.state = lambda *_: SimpleNamespace(truncated=False, arm=lambda _: SimpleNamespace(joints=[0.]))
    controller.provider.host.driver = SimpleNamespace(squeezing=lambda _: False)
    opening = dict(jaw_clearance_m=.012, required_clearance_m=.002, sweep_clearance_m=.02)
    direction = np.array([np.sqrt(3.) / 2., .5, 0.])
    across = np.array([-.5, np.sqrt(3.) / 2., 0.])
    points = np.array([along * direction + width * across + [0., 0., .81]
                       for along in np.linspace(-.04, .04, 9) for width in (-.004, .004)])
    monkeypatch.setattr(geometry, "outline_points", lambda _: points)

    def clearance_at(pose):
        if abs(pose[:3, 1] @ across) > .999:
            return opening
        if baseline_fits:
            return {**opening, "jaw_clearance_m": .02}
        return {"reason": "target_does_not_fit_open_jaws"}

    controller.provider.grasp_clearance = lambda *_: SimpleNamespace(
        target=True, rig=controller.provider.host.rig, contact_offsets=lambda _: [(0., 0.)],
        table_clear_contact_z=lambda _: .77, contact_clearance=clearance_at,
        path_clearance=lambda *_, **__: opening)
    monkeypatch.setattr(robodojo_tools, "_plan", lambda _arm, _state, _goal, path, _starts:
                        ([[.1]], path, None, None))
    assert bool(controller.proposals("1")["candidates"]) == baseline_fits
    pending = controller.task_geometry("1", required_fields=["axis"])
    graph = dict(schema=1, steps=[dict(id="hull", op="outline"), dict(id="heading", op="axis", inputs=["hull"])],
                 outputs={"axis": "heading"})
    accepted = controller.run_geometry_program(pending["request_id"], graph)
    assert accepted["status"] == "OK"
    assert accepted["fields"]["axis"]["grade"] == "COARSE_VISUAL_HULL"
    # A round cloud cannot acquire an axis by proposing only a narrow subset.
    round_hull = np.array([[x, y, .81] for x in (-.04, -.02, 0., .02, .04)
                           for y in (-.04, -.02, 0., .02, .04)])
    false_axis = Value("axis", [1., 0., 0.], (2, 7, 12, 17, 22), "outline")
    assert validate_output("axis", false_axis, (), round_hull) is None
    chosen = controller.proposals("1")["candidates"][0]
    assert chosen["candidate_status"] == "READY" and chosen["checks"]["native_path"] == "PASS"
    detailed = next(event for event in reversed(log) if event["kind"] == "gaph_candidate_details")
    assert detailed["program_axis"]["ready_before_dedup"] >= 1
    assert detailed["program_axis"]["evidence_id"] == accepted["fields"]["axis"]["evidence_id"]
    if not baseline_fits:
        assert chosen["angles_deg"][1] == pytest.approx(120.)
        assert detailed["candidates"][0]["geometry_axis_evidence_id"] == accepted["fields"]["axis"]["evidence_id"]


def test_disabling_reuse_does_not_reuse_stale_candidates():
    controller, clock, _ = adaptive(reuse=False)
    clock["step"] = 4
    controller.provider.remeasure = lambda _identity: dict(error="backend unavailable")
    assert controller.task_geometry("1")["status"] == "BACKEND_ERROR"


def test_version_bound_query_requires_explicit_refresh_after_expiration():
    controller, clock, _ = adaptive(max_age_steps=1)
    clock["step"] = 2
    calls = []

    def remeasure(identity):
        calls.append(identity)
        snapshot = sample()
        controller.state.adaptive_observation(identity, snapshot["measurement"], snapshot["frames"],
                                              object(), clock["step"])
        return snapshot["measurement"]

    controller.provider.remeasure = remeasure
    assert controller.task_geometry("1", expected_state_version=1)["status"] == "STATE_STALE"
    assert calls == []
    assert controller.refresh("1")["state_version"] == 2
    assert controller.task_geometry("1", expected_state_version=2)["status"] == "OK"


@pytest.mark.parametrize(("change_step", "wrong_instance", "expected"), [
    (True, False, "STATE_STALE"),
    (False, True, "IDENTITY_AMBIGUOUS"),
])
def test_primary_measurement_cannot_commit_wrong_instance_or_old_frame(change_step, wrong_instance, expected):
    pytest.importorskip("hexashell")
    from pyrualean.hosts.hexashell_perception import HexaShellPerception

    controller, clock, _ = adaptive()
    provider = HexaShellPerception.__new__(HexaShellPerception)
    provider.adaptive, provider.view_poses = controller, {}
    original = controller.record("1"), controller.record("2")

    def measure(_target):
        if change_step:
            clock["step"] += 1
        return SimpleNamespace(id=2 if wrong_instance else 1, found=True, views=[], step=0,
                               label="observed", err_mm=2., size=(.1, .05, .02), center_xyz=[0., 0., .8],
                               top=.81, grip_yaw=0., warning=None, on="table", notes=[])

    provider.scene = SimpleNamespace(measure=measure)
    controller.provider.remeasure = lambda identity: provider._measure(object(), expected_instance_id=identity)
    clock["step"] = 1
    result = controller.refresh("1")
    assert result["status"] == expected
    assert not result["measurement"]["found"]
    assert controller.record("1") is original[0] and controller.record("2") is original[1]
    assert not provider.view_poses


def test_opening_one_gripper_only_clears_its_own_unverified_attachment():
    controller, clock, _ = adaptive()
    controller.robo.OPEN = -1
    controller.invalidate("gripper_close", identity="1", attachment="UNKNOWN", attachment_arm="left")
    controller.invalidate("gripper_close", identity="2", attachment="UNKNOWN", attachment_arm="right")
    controller.motion = lambda *_: clock.update(step=1)

    controller.robo._stateful("grip", {"arm": "left", "gripper": controller.robo.OPEN}, None)

    assert controller.record("1")["attachment"] == "FREE"
    assert controller.record("1")["attachment_arm"] is None
    assert controller.record("2")["attachment"] == "UNKNOWN"
    assert controller.record("2")["attachment_arm"] == "right"
    assert controller.task_geometry("2")["status"] == "STATE_STALE"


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
    assert response["layer"] == "L1"
    assert response["fields"]["region_3d"]["layer"] == "L1"
    assert controller.pick("1")["recipe"] == 1
    assert controller.counters["online_trigger"] == 0
    assert controller.planner_budget() is None
    assert [e["layer"] for e in log if e["kind"] == "gaph_geometry_program"] == ["L1"]
    assert json.loads(path.read_text())["recipes"][0]["program_hash"] == program_hash(graph)


def test_hybrid_falls_back_to_online_when_frozen_recipe_does_not_apply(tmp_path):
    import json
    from pyrualean.geometry_program import program_hash

    graph = branch_program()
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(dict(schema=1, recipes=[dict(id="three-view", fields=["region_3d"], min_views=3,
        program=graph, program_hash=program_hash(graph))])))
    controller, _, log = adaptive(recipes=True, online=True, active_view=False, registry=str(path))
    pending = controller.task_geometry("1", required_fields=("region_3d",))
    assert pending["status"] == "NEED_GEOMETRY_PROGRAM"
    assert controller.pick("1")["recipe"] == 0
    assert controller.run_geometry_program(pending["request_id"], graph)["status"] == "OK"
    assert [event["layer"] for event in log if event["kind"] == "gaph_geometry_program"] == ["L2"]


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
