"""Live semantic proposals and calibrated features, without task-specific extractors."""
import json
import os
from itertools import combinations
from time import monotonic

import cv2
import numpy as np

from .arms import _to_png
from .contact_features import fit_opening, visible_rims, visible_rim_arc
from .hosts import robodojo_tools as tools, robodojo_sight as sight
from .phase_geometry import triangulate_point
from . import sam3_grasp


def ask_frames(images, prompt, *, timeout=25.):
    """One bounded request to the already configured visual model; no implicit retry."""
    from .openai_runtime import image_part
    from .openai_stream import streaming_transport

    content = [{"type": "text", "text": prompt}]
    for name, rgb in images.items():
        content += [{"type": "text", "text": name}, image_part(_to_png(rgb))]
    body = {"model": os.environ["PYRUALEAN_MODEL"], "temperature": 0, "max_tokens": 2200,
            "response_format": {"type": "json_object"},
            "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    post = streaming_transport(os.environ["OPENAI_API_KEY"], lambda *a, **kw: None)
    code, result = post(os.environ["PYRUALEAN_BASE_URL"].rstrip("/") + "/chat/completions", body, timeout)
    if code != 200:
        raise RuntimeError(f"Interaction vision HTTP {code}")
    text = result["choices"][0]["message"]["content"].strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    data = json.loads(text)
    # Some JSON-mode endpoints wrap their single structured answer in an array.
    # Accept only an unambiguous singleton, never choose among multiple answers.
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        data = data[0]
    if not isinstance(data, dict):
        raise ValueError('Expected one interaction observation object, got ' + json.dumps(data)[:700])
    return data


def pixel(value, shape):
    try:
        xy = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if xy.shape != (2,) or not np.isfinite(xy).all() or (xy < 0).any() or (xy > 1000).any():
        return None
    return [float(xy[1] * (shape[0] - 1) / 1000), float(xy[0] * (shape[1] - 1) / 1000)]


def contact_intent(instruction, ask):
    """Resolve the requested relation independently of the currently visible affordance."""
    intent = ask({}, 'Classify the FIRST destination contact required AFTER the initial grasp in this '
                 'instruction. Ignore preliminary pickup/lift. Return JSON {relation,source_feature,'
                 'destination_feature,object_query,terminal_after_relation}. terminal_after_relation '
                 'is true only if completing this relation can finish the ENTIRE instruction; false '
                 'when another operation or later subgoal remains. This proposes a completion review, '
                 'not automatic success. object_query is the object appearance '
                 'and category without camera-relative location. '
                 'relation: lift = ONLY pick up with no destination; place_on = '
                 'rest ON supporting material; pass_through = enter an opening (including insertion); '
                 'align = align without entering. Features each have kind (point,axis,opening,plane) '
                 'and description. For an elongated part the source is its ACTIVE TIP, with an axis '
                 'originating at that tip and directed INTO the body, not its center or opposite end. '
                 'Do not invent dimensions or positions. Instruction: ' + instruction)
    if intent.get('relation') not in ('lift', 'place_on', 'align', 'pass_through'):
        raise ValueError('Unresolved instructed contact relation')
    intent['terminal_after_relation'] = intent.get('terminal_after_relation') is True
    for key in ('source_feature', 'destination_feature'):
        if not isinstance(intent.get(key), dict) or intent[key].get('kind') not in ('point', 'axis', 'opening', 'plane'):
            if intent['relation'] == 'lift':
                # A lift-only instruction has no destination contact. Optional
                # part annotations must not prevent selecting and grasping it.
                intent[key] = dict(kind='point', description=(
                    'visible graspable material' if key == 'source_feature' else 'none'))
            else:
                raise ValueError('Unresolved instructed contact feature')
    return intent


def describe(images, instruction, ask, *, intent=None, generic=False):
    prompt = ("Use the current RGB to prepare this local manipulation: " + instruction +
              "\nReturn JSON: target (unique visual segmentation phrase), target_xy (normalized xy "
              "0..1000 in cam_head, on visible target material), reference (visual phrase or null), "
              "reference_xy (same coordinates or null), relation (lift, place_on, align, or pass_through), "
              "reference names the visible physical object carrying the destination feature, not empty space. "
              "Relation definitions: lift means no destination contact; place_on means resting ON a "
              "supporting material surface; pass_through means the active part ENTERS an opening "
              "(including insertion into a hole); align means alignment without entry or support. "
              "source_feature and destination_feature (each {description, kind, extent}, extent lower, upper "
              "or null for a support boundary; kind point, axis, opening "
              "or plane), grasp_region (visible stable contact region description), keep_free "
              "(functional region that fingers must leave accessible). Select ONE intended target and "
              "the FIRST intended physical relation AFTER the INITIAL grasp, not a preliminary lift and "
              "not a later regrasp. Use lift only for a lift-only instruction with no subsequent placement. For place_on, source is the bottom support contact "
              "and destination is the top supporting surface, not either object center. Distinguish an opening's empty center from material. "
              "Also return terminal_regrasp_lift_m: a positive distance in metres ONLY when the instruction explicitly ends after releasing, reobserving and lifting the same target again; otherwise null. Use only the instructed distance, never invent one. "
              "Give no world coordinates or invented dimensions. Use null when not visible.")
    if generic:
        prompt = prompt.replace(
            'For place_on, source is the bottom support contact and destination is the top supporting surface, not either object center.',
            'For support, name the contact regions required by the instruction. Do not assume flat faces, an upright orientation, or a known shape.')
    if intent is not None:
        prompt += '\nThe instructed physical relation is already resolved: ' + json.dumps(intent) + '. Ground these features; do not replace the relation with a preliminary lift.'
    data = ask(images, prompt)
    if intent is not None:
        # Visual grounding supplies appearance and instance coordinates, not a
        # different goal. Preserve the language-resolved physical feature roles.
        data.update({key: intent[key] for key in ('relation', 'source_feature', 'destination_feature')})
        data['terminal_after_relation'] = intent.get('terminal_after_relation', False)
    if data.get("relation") not in ("lift", "place_on", "align", "pass_through"):
        raise ValueError("Unresolved physical relation")
    if not isinstance(data.get("target"), str) or not data["target"].strip():
        raise ValueError("Unresolved selected target")
    destination = data.get('destination_feature') or {}
    contradictory = (data['relation'] == 'lift' and destination.get('kind') in ('opening', 'axis', 'plane')
                     or data['relation'] == 'place_on' and destination.get('kind') == 'opening')
    if contradictory:
        repair = ask(images, 'The proposed relation contradicts the destination feature: lift has no '
                     'destination; place_on rests on material; pass_through enters an opening. '
                     'Resolve the intended physical relation from the instruction: ' + instruction +
                     '\nProposal: ' + json.dumps(data) +
                     '\nKeep the selected target. Return JSON {relation: lift|place_on|align|pass_through, '
                     'reference: visible physical object carrying the destination or null, '
                     'reference_xy: normalized xy 0..1000 on reference material or null, '
                     'source_feature: {kind,description,extent}, destination_feature: {kind,description,extent}}. '
                     'Use the first required contact relation after grasp, not the preliminary lift. '
                     'For an elongated part, source axis starts at its active end and points into the body. '
                     'For lift-only, destination_feature must be {kind:point,description:none}.')
        if repair.get('relation') not in ('lift', 'place_on', 'align', 'pass_through'):
            raise ValueError('Unresolved physical relation')
        data.update({k: repair[k] for k in ('relation', 'reference', 'reference_xy',
                                          'source_feature', 'destination_feature') if k in repair})
        if data['relation'] == 'lift' and (data.get('destination_feature') or {}).get('kind') in ('opening', 'axis', 'plane'):
            raise ValueError('Contradictory lift and destination contact relation')
        if data['relation'] == 'place_on' and (data.get('destination_feature') or {}).get('kind') == 'opening':
            raise ValueError('Contradictory support surface and destination opening')
    for key in ("source_feature", "destination_feature"):
        item = data.get(key)
        if not isinstance(item, dict) or item.get("kind") not in ("point", "axis", "opening", "plane"):
            if key == "destination_feature" and data["relation"] == "lift":
                data[key] = {"kind": "point", "description": "none"}
            else:
                raise ValueError("Unresolved feature description")
        extent = data[key].get('extent')
        # Some structured clients encode an optional scalar as [value, null].
        if isinstance(extent, list) and len([v for v in extent if v is not None]) == 1:
            extent = next(v for v in extent if v is not None)
        if extent not in (None, 'lower', 'upper'):
            extent = None  # Optional geometry metadata must not prevent a valid native grasp.
        data[key]['extent'] = extent
    if data['relation'] == 'place_on' and not generic:
        # Legacy shape-conditioned path; the generic observer preserves feature types.
        # This relation defines support bounds, independent of object category and support height.
        for key, extent in (('source_feature', 'lower'), ('destination_feature', 'upper')):
            data[key] = {**data[key], 'kind': 'plane', 'extent': extent}
    if data['relation'] != 'lift' and not data.get('reference'):
        # Preserve the already resolved target and relation. An aperture is empty
        # space, but its surrounding material is still a segmentable reference.
        repair = ask(images, 'Resolve only the missing reference in this RGB manipulation: '
                     + instruction + '\nAlready selected: ' + json.dumps(data) +
                     '\nReturn JSON {reference: visual phrase naming the physical object that carries '
                     'the destination feature, reference_xy: normalized xy 0..1000 on its visible '
                     'material in cam_head}. Do not change the selected target or invent hidden objects. '
                     'Use null if no reference is visible.')
        if not isinstance(repair.get('reference'), str) or not repair['reference'].strip():
            raise ValueError('A contact relation requires a visually selected reference')
        data.update(reference=repair['reference'], reference_xy=repair.get('reference_xy'))
    return data


def choose_instance(rgb, masks, numbers, description, point, ask):
    """Choose among visible mask hypotheses, rather than trusting an approximate pixel."""
    if not masks:
        return None
    annotated = np.asarray(rgb).copy()
    for number, mask in zip(numbers, masks):
        rows, cols = np.nonzero(mask)
        if not len(rows):
            continue
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(annotated, contours, -1, (255, 70, 180), 1)
        x, y = int(cols.min()), max(15, int(rows.min()) - 3)
        cv2.putText(annotated, str(number), (x, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3)
        cv2.putText(annotated, str(number), (x, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 0), 1)
    if point is not None:
        r, c = np.rint(point).astype(int)
        cv2.drawMarker(annotated, (c, r), (40, 255, 40), cv2.MARKER_CROSS, 15, 2)
    reply = ask({'cam_head': annotated},
                'Select the ONE numbered segmented instance matching: ' + description +
                ('. The green cross is the previous visual selection: keep that SAME instance. '
                 'It is approximate and can lie just outside material; use appearance to resolve it, '
                 'never choose a different similar object just because its number is smaller.' if point is not None else '') +
                '. A contour covering the table or several objects is not a single target instance. '
                'Use the original visual appearance, not contour size. Return JSON '
                '{"candidate_number": integer or null}. Valid numbers: ' + json.dumps(numbers))
    number = reply.get('candidate_number')
    if type(number) is not int or number not in numbers:
        return None
    if point is not None:
        from .interaction_state import select_mask
        # A precise point on a distinct, compact candidate is positive identity
        # evidence. Do not silently replace it with another numbered instance.
        plausible = [mask if mask.sum() <= .45 * mask.size else np.zeros_like(mask) for mask in masks]
        selected = select_mask(plausible, point)
        if selected is not None and numbers[selected] != number:
            return None
    return numbers.index(number)


def fit_feature(samples, kind):
    """Fuse synchronized, named physical features; partial evidence remains explicit."""
    result = {"status": "unknown", "kind": kind, "reason": "insufficient_correspondence",
              "visible_views": len(samples)}
    if len({s["step"] for s in samples}) > 1:
        return {**result, "reason": "asynchronous_object_observations"}
    viable = [s for s in samples if s.get("center_rc") is not None]
    fits = []
    result["rejected_pairs"] = []
    for pair in combinations(viable, 2):
        fit = triangulate_point([s["view"] for s in pair], [s["center_rc"] for s in pair],
                                pixel_sigma_px=2., min_ray_angle_deg=8.,
                                max_reprojection_px=3., max_std_m=.008)
        if fit["status"] != "ok":
            result["rejected_pairs"].append(dict(cameras=[s.get("camera") for s in pair],
                reason=fit.get("reason"), diagnostics=fit.get("diagnostics")))
        if fit["status"] == "ok":
            fits.append((max(fit["std_xyz_m"]), pair, fit))
    if not fits:
        if result['rejected_pairs']:
            reasons = {p['reason'] for p in result['rejected_pairs']}
            result['reason'] = next(iter(reasons)) if len(reasons) == 1 else 'no_accepted_geometric_pair'
        return result
    # Independent stereo pairs must agree; do not select only a convenient pair.
    if any(np.linalg.norm(np.subtract(a[2]["xyz_m"], b[2]["xyz_m"])) > .012
           for a, b in combinations(fits, 2)):
        return {**result, "reason": "cross_view_conflict"}
    sigma, pair, fit = min(fits, key=lambda item: item[0])
    result.update(status="ok", reason=None, xyz_m=fit["xyz_m"], sigma_m=max(.002, sigma),
                  covariance_m2=fit['covariance_m2'], diagnostics=fit["diagnostics"], axis=None, radius_m=None)
    if kind in ("opening", "plane"):
        rims = [s for s in samples if s.get("rim_rc") is not None]
        if len(rims) >= 2:
            opening = fit_opening([s["view"] for s in rims], [s["rim_rc"] for s in rims], fit["xyz_m"])
            result["rim_fit"] = opening
            if opening["status"] == "ok":
                result.pop('covariance_m2', None)  # the rim fit estimates a different center
                result.update(xyz_m=opening["center_xyz_m"], axis=opening["axis"],
                              radius_m=min(opening["radii_m"]))
        # A center alone supplies translation, not a certified aperture or surface normal.
        return result
    ends = [s for s in samples if s.get("end_rc") is not None]
    if len(ends) >= 2:
        direction = triangulate_point([s["view"] for s in ends[:3]], [s["end_rc"] for s in ends[:3]],
                                      min_ray_angle_deg=8., max_reprojection_px=3., max_std_m=.008)
        if direction["status"] == "ok":
            vector = np.subtract(direction["xyz_m"], result["xyz_m"])
            if np.linalg.norm(vector) > .015:
                result["axis"] = (vector / np.linalg.norm(vector)).tolist()
    radii = []
    for sample in pair:
        edge = sample.get("edge_rc")
        if edge is not None:
            view = sample["view"]
            _, _, distance = view.project(result["xyz_m"])
            radii.append(float(np.linalg.norm(np.subtract(edge, sample["center_rc"])) * distance / view.fx))
    if len(radii) == 2 and max(radii) - min(radii) < .004:
        result["radius_m"] = max(radii)  # Conservative material radius.
    return result


class FeatureObserver:
    def __init__(self, loop):
        self.loop = loop
        self.primitives = loop.recovery.perception.primitives

    def snapshot(self):
        step = self.primitives.env.get_status()["step"]
        obs = tools._obs(self.primitives)
        images = {name: np.asarray(item["color"])[..., :3] for name, item in obs["vision"].items()
                  if name in ("cam_head", "cam_left_wrist", "cam_right_wrist")}
        return step, obs, images

    def measure(self, state, *, semantic=True):
        step, obs, images = self.snapshot()
        # Camera poses, robot occlusion and held-object prediction must describe
        # this same image. robo.state() reads a separately recorded tool state.
        shown = tools._shown(obs)
        prompt = ("Inspect these synchronized RGB views of the SAME selected target: " +
                  json.dumps(state.description) +
                  "\nReturn JSON {views:{camera:{source:{center_xy,end_xy,edge_xy}, "
                  "destination:{center_xy,end_xy,edge_xy},grasp_xy}}}. All xy are normalized "
                  "0..1000 in that named image. center is the specified physical feature, "
                  "end is a second identifiable point on its directed axis (from active tip toward "
                  "body), edge is material radius at that tip. Use null for unseen or ambiguous "
                  "points. Match the SAME physical features across views, not different silhouette "
                  "corners. grasp_xy is a visible stable grasp region leaving keep_free accessible. "
                  "Do not infer hidden geometry or substitute another instance.")
        # Visible instance geometry does not require a language-model part label.
        # Callers needing only material correspondence skip that API entirely.
        raw = {}
        proposals = dict(status='not_requested')
        if semantic:
            try:
                raw = self.loop.ask(images, prompt)
                proposals = dict(status='observed')
            except (OSError, RuntimeError, ValueError) as exc:
                if (getattr(self.loop, 'active_perception', None) is None or
                        getattr(self.primitives, 'visible_matcher', None) is None):
                    raise
                proposals = dict(status='unavailable', reason=str(exc))
        if self.primitives.env.get_status()["step"] != step:
            return {"step": step, "status": "unknown", "reason": "stale_snapshot"}
        samples = {"source": [], "destination": [], "grasp": []}
        silhouettes = {"source": [], "destination": []}
        anchors, diagnostics = {}, {}
        visible_frames = {"source": {}, "destination": {}, "grasp": {}}
        memory = (getattr(self.primitives, 'instance_geometry', None)
                  if getattr(self.loop, 'active_perception', None) is not None else None)
        matcher = getattr(self.primitives, 'visible_matcher', None)
        from .object_state import object_id
        for camera, rgb in images.items():
            view = tools._view(camera, shown)
            if view is None:
                continue
            reading = raw.get("views", {}).get(camera, {})
            if not isinstance(reading, dict):
                reading = {}  # Unseen semantic parts do not suppress instance geometry.
            occluders = sight.robot_pixels(view, shown, own=tools._WRISTS.get(camera),
                                           scale=1., between=False)
            instance_masks = {}
            for owner_name, target in (("source", state.target), ("destination", state.reference_target)):
                if target is None:
                    continue
                surface = target.surface
                anchor = np.asarray(target.center)
                if owner_name == "source" and state.holder:
                    start = self.loop.recovery.perception.carried.get(state.holder)
                    if start is None:
                        closed = self.loop.recovery.perception.closed.get(state.holder)
                        start = closed[0] if closed else getattr(self.loop, 'close_observation', None)
                    if start is not None:
                        from .hosts import robodojo_kinematics as kin
                        from .robodojo import _arm_state
                        hand = _arm_state(shown, state.holder)
                        reference = start.hand
                        if getattr(start, 'before', None) is not None:
                            reference = _arm_state(tools._shown(start.before), state.holder)
                        rotation = kin.rot_from_quat(hand.eef_quat) @ kin.rot_from_quat(reference.eef_quat).T
                        delta = np.subtract(hand.tcp_pos, reference.tcp_pos)
                        anchor = sam3_grasp.carried_surface(anchor, delta, rotation, reference.tcp_pos)
                        surface = sam3_grasp.carried_surface(surface, delta, rotation, reference.tcp_pos)
                _, masks, robot = sam3_grasp.observe(self.primitives, obs, camera, target.query)
                predicted = sam3_grasp.expected_region(view, surface, robot)
                index, _, overlap = sam3_grasp.associate(predicted, masks)
                reference = memory.reference_view(object_id(state, owner_name), step, camera) if memory else None
                recovery = []
                method = 'projected_silhouette'
                if index is None and reference is not None and hasattr(matcher, 'associate_reference'):
                    index, recovery = matcher.associate_reference(reference, view, rgb, [m & ~robot for m in masks])
                    if index is not None:
                        method = 'static_reference_correspondence'
                diagnostics.setdefault(camera, {})[owner_name] = dict(mask_count=len(masks), overlap=float(overlap),
                    matched=index is not None, predicted_center_world_m=np.asarray(anchor).tolist(),
                    predicted_center_rc=[float(v) for v in view.project(anchor)[:2]],
                    method=method, reference_candidates=recovery)
                if index is not None:
                    instance_masks[owner_name] = masks[index]
                    silhouettes[owner_name].append((view, masks[index], robot))
                    anchors[owner_name] = anchor
                    clean = masks[index] & ~robot
                    visible_frames[owner_name][camera] = dict(view=view, rgb=rgb, mask=clean)
                    if owner_name == 'source':
                        visible_frames['grasp'][camera] = visible_frames[owner_name][camera]
            for name in samples:
                value = reading.get(name, {}) if name != "grasp" else {"center_xy": reading.get("grasp_xy")}
                if not isinstance(value, dict):
                    continue
                sample = {"step": step, "view": view, "camera": camera}
                for old, new in (("center_xy", "center_rc"), ("end_xy", "end_rc"), ("edge_xy", "edge_rc")):
                    sample[new] = pixel(value.get(old), view.shape)
                center = sample["center_rc"]
                reading_diagnostic = diagnostics.setdefault(camera, {}).setdefault(name, {})
                if center is None:
                    reading_diagnostic['proposal_rejection'] = 'not_visible_or_ambiguous'
                    continue
                r, c = np.rint(center).astype(int)
                if occluders is not None and occluders[r, c]:
                    reading_diagnostic["proposal_rejection"] = "robot_occlusion"
                    continue
                mask = instance_masks.get("source" if name == "grasp" else name)
                if mask is None:
                    reading_diagnostic["proposal_rejection"] = "no_associated_instance"
                    continue
                feature = state.description.get(name + "_feature", {})
                # Empty opening centers are allowed only inside the selected instance's hull.
                region = mask.astype(np.uint8).copy()
                if feature.get("kind") == "opening":
                    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(region, contours, -1, 1, -1)
                region = cv2.dilate(region, np.ones((5, 5), np.uint8))
                if not region[r, c]:
                    reading_diagnostic["proposal_rejection"] = "outside_selected_instance"
                    continue
                if feature.get("kind") in ("opening", "plane"):
                    ignored = np.zeros(view.shape, bool) if occluders is None else occluders
                    rims = visible_rims(mask, ignored, center)
                    if len(rims) == 1:
                        sample["rim_rc"] = rims[0]
                    elif not rims:
                        sample["rim_rc"] = visible_rim_arc(rgb, mask, ignored, center)
                reading_diagnostic["proposal_rejection"] = None
                samples[name].append(sample)
        import hashlib
        digest = hashlib.sha256()
        for camera, rgb in sorted(images.items()):
            digest.update(camera.encode())
            digest.update(np.ascontiguousarray(rgb).tobytes())
        result = {"step": step, "status": "observed", "evidence_id": digest.hexdigest(),
                  "semantic_proposals": proposals}
        # Keep bounded keyframes in the existing instance state. Cameras can
        # move while an unheld object remains still; do not combine held views.
        if memory is not None:
            references = {}
            for role in ('source', 'destination'):
                identity = object_id(state, role)
                current = visible_frames[role]
                if identity is None or not current:
                    continue
                for camera, newest in list(current.items()):
                    previous_frames = memory.reference_candidates(identity, step, camera)
                    for rank, previous in enumerate(previous_frames):
                        if np.allclose(previous['view'].pose, newest['view'].pose, atol=1e-5):
                            continue
                        key = 'previous:' + camera + (f":{previous['step']}" if rank else '')
                        current[key] = dict(view=previous['view'], rgb=previous['rgb'], mask=previous['mask'],
                                            reference_camera=camera, reference_rank=rank)
                        if role == 'source':
                            visible_frames['grasp'][key] = current[key]
                        references.setdefault(role, []).append(dict(step=previous['step'], camera=camera, frame_key=key,
                            evidence_id=previous['evidence_id'], assumption='unheld_instance_without_known_motion'))
                    memory.retain_view(identity, step, camera, newest, result['evidence_id'])
            result['temporal_references'] = references
        for name in samples:
            kind = state.description.get(name + "_feature", {}).get("kind", "point")
            matcher = getattr(self.primitives, 'visible_matcher', None)
            if matcher is not None and getattr(self.loop, 'active_perception', None) is not None:
                from .visible_correspondence import measure_visible_feature
                result[name] = measure_visible_feature(matcher,
                    state.description.get(name + '_feature', {}), samples[name], visible_frames[name],
                    center_prior=anchors.get(name))
            else:
                result[name] = fit_feature(samples[name], kind)
            reference = result.get('temporal_references', {}).get('source' if name == 'grasp' else name)
            if reference is not None:
                result[name]['temporal_reference'] = reference
                if 'visible_surface' in result[name]:
                    result[name]['visible_surface']['temporal_reference'] = reference
            feature = state.description.get(name + '_feature', {})
            if kind == 'plane' and feature.get('extent') in ('lower', 'upper') and name in anchors:
                from .placed_geometry import measure_silhouettes
                target = state.target if name == 'source' else state.reference_target
                radius = float(np.clip(max(np.ptp(target.surface, axis=0)) + .025, .045, .12))
                hull = measure_silhouettes(silhouettes[name], anchors[name], radius)
                if hull is not None:
                    # A visual hull is an outer envelope: its extrema need not be physical
                    # contact faces. Keep it as a constraint, never manufacture a 4-mm point
                    # measurement from an unobserved support boundary.
                    result[name]['support_envelope'] = hull
                    if result[name]['status'] != 'ok':
                        result[name]['constraint_reason'] = 'support_envelope_without_contact_measurement'
        if self.primitives.env.get_status()['step'] != step:
            return dict(step=step, status='unknown', reason='stale_snapshot')
        if memory is not None and getattr(self.primitives, 'temporal_tracking', False):
            self.primitives.active_instance_id = object_id(state, 'source')
            for role in ('source', 'destination'):
                memory.retain_anchors(object_id(state, role), result[role], visible_frames[role], step, result['evidence_id'])
        result["association"] = diagnostics
        from .perception_quality import quality
        result["quality"] = quality(result)
        result["pixels"] = {name: [{k: v for k, v in sample.items() if k not in ("view", "rim_rc")}
                                  for sample in rows] for name, rows in samples.items()}
        return result
