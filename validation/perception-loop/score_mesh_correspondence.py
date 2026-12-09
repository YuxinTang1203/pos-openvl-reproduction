"""Offline-only visible-surface labels from recorded poses and original USD meshes.

Never imported by perception. Models run first without this file or its labels.
Mesh ray intersections establish material correspondences and self-occlusion;
recorded SAM masks screen external occlusion, which is not exact scene depth.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from pyrualean.openvl_geometry import calibrated_view
from pyrualean.hosts.robodojo_kinematics import rot_from_quat
from pyrualean.visible_correspondence import contains


def load_mesh(asset):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(asset))
    cache = UsdGeom.XformCache()
    root_transform = np.array(cache.GetLocalToWorldTransform(stage.GetDefaultPrim()))
    # The simulator writes the rigid body's root pose. Authored root placement
    # is replaced, not composed with the recorded pose. Child transforms remain.
    if not np.allclose(root_transform[:3, :3].T @ root_transform[:3, :3], np.eye(3), atol=1e-6):
        raise ValueError('Evaluator needs the simulator scale for a scaled asset root')
    meshes, details = [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        geom = UsdGeom.Mesh(prim)
        if geom.ComputeVisibility() == 'invisible' or geom.ComputePurpose() in ('guide', 'proxy'):
            continue
        counts = np.array(geom.GetFaceVertexCountsAttr().Get())
        scheme = str(geom.GetSubdivisionSchemeAttr().Get())
        if not np.all(counts == 3) or scheme != 'none':
            raise ValueError(f'Exact triangle evaluator requires unsubdivided triangles: {prim.GetPath()} {scheme}')
        vertices = np.array(geom.GetPointsAttr().Get())
        matrix = np.array(cache.GetLocalToWorldTransform(prim)) @ np.linalg.inv(root_transform)
        # Gf stores row-vector transforms. Preserve asset units: the simulator
        # references the asset with these numeric transforms, not a unit guess.
        vertices = (np.c_[vertices, np.ones(len(vertices))] @ matrix)[:, :3]
        faces = np.array(geom.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        meshes.append(trimesh.Trimesh(vertices=vertices, faces=faces, process=False))
        details.append(dict(prim=str(prim.GetPath()), vertices=len(vertices), triangles=len(faces), scheme=scheme))
    if not meshes:
        raise ValueError(f'No render mesh in {asset}')
    mesh = trimesh.util.concatenate(meshes)
    return mesh, dict(path=str(asset), sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
                      bounds=mesh.bounds.tolist(), stage_meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
                      replaced_authored_root_transform=root_transform.tolist(), prims=details)


def hits(mesh, origins, directions):
    if not len(origins):
        return np.empty((0,3))
    locations, indices, _ = mesh.ray.intersects_location(origins, directions, multiple_hits=False)
    result = np.full((len(origins), 3), np.nan)
    result[indices] = locations
    return result


def labels_for(case, queries, truth, frozen):
    queries = np.asarray(queries).reshape(-1, 2)
    refs = case.get('reference_cases', [case['id'], case['id']])
    a, b = [truth[key] for key in refs]
    asset = Path(a['asset_metadata']).with_name('object.usdz')
    mesh, provenance = load_mesh(asset)
    if not len(queries):
        return [], provenance
    if not np.allclose(mesh.bounds, a['bounds'], atol=.001):
        raise ValueError(f"Asset bounds disagree with recorded simulator scale: {case['id']}")
    views = [calibrated_view(c) for c in case['cameras']]
    rotations = [rot_from_quat(t['orientation']) for t in (a, b)]
    positions = [np.asarray(t['position']) for t in (a, b)]
    origin = (views[0].pos-positions[0]) @ rotations[0]
    directions = views[0].rays(queries[:, 0], queries[:, 1]) @ rotations[0]
    local = hits(mesh, np.repeat(origin[None], len(queries), axis=0), directions)
    world_a = local @ rotations[0].T + positions[0]
    world_b = local @ rotations[1].T + positions[1]
    rr, cc, depth = views[1].project(world_b)
    expected_rc = np.c_[rr, cc]
    valid = np.isfinite(local).all(axis=1) & (depth > 0)
    self_visible = np.zeros(len(queries), bool)
    if valid.any():
        origin_b = (views[1].pos-positions[1]) @ rotations[1]
        target_hit = hits(mesh, np.repeat(origin_b[None], valid.sum(), axis=0), local[valid]-origin_b)
        self_visible[valid] = np.linalg.norm(target_hit-local[valid], axis=1) < 1e-5
    with np.load(frozen/case['packet']) as data:
        mask_visible = np.zeros(len(queries), bool)
        mask_visible[valid] = contains(data['mask_b'], expected_rc[valid])
    rows = []
    for i in range(len(queries)):
        rows.append(dict(source_hits_asset=bool(valid[i]), self_visible=bool(self_visible[i]),
                         target_mask_support=bool(mask_visible[i]), eligible=bool(valid[i] and self_visible[i] and mask_visible[i]),
                         xyz_m=world_a[i].tolist() if valid[i] else None,
                         target_rc=expected_rc[i].tolist() if valid[i] else None))
    return rows, provenance


def summarize(rows):
    eligible = [r for r in rows if r['eligible']]
    accepted = [r for r in eligible if r['accepted']]
    measured = [r for r in rows if r['accepted'] and r['error_mm'] is not None]
    errors = [r['error_mm'] for r in measured]
    return dict(queries=len(rows), eligible=len(eligible), accepted_all=sum(r['accepted'] for r in rows),
        accepted_eligible=len(accepted), accepted_ineligible=sum(r['accepted'] and not r['eligible'] for r in rows),
        correct_2px=sum(r['accepted'] and r['error_px'] <= 2 for r in eligible),
        correct_5px=sum(r['accepted'] and r['error_px'] <= 5 for r in eligible),
        correct_2mm=sum(r['accepted'] and r['error_mm'] <= 2 for r in eligible),
        correct_5mm=sum(r['accepted'] and r['error_mm'] <= 5 for r in eligible),
        correct_10mm=sum(r['accepted'] and r['error_mm'] <= 10 for r in eligible),
        measured_error_median_mm=float(np.median(errors)) if errors else None,
        measured_error_p95_mm=float(np.percentile(errors, 95)) if errors else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reports', type=Path, nargs='+', required=True)
    p.add_argument('--frozen', type=Path, required=True)
    p.add_argument('--truth', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    cases = {c['id']: c for c in json.loads((args.frozen/'manifest.json').read_text())['cases']}
    truth = json.loads(args.truth.read_text())
    result = dict(label_scope='Original triangle surface, recorded pose and calibrated rays; target SAM mask screens external occlusion. Not exact full-scene depth.',
                  truth_sha256=hashlib.sha256(args.truth.read_bytes()).hexdigest(), models=[])
    for path in args.reports:
        report = json.loads(path.read_text())
        model = dict(model=report['model'], report_path=str(path),align_roll=report.get('align_roll',False),
                     sampling=report.get('sampling','uniform'),report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), cases=[])
        combined = []
        for row in report['cases']:
            labels, asset = labels_for(cases[row['id']], np.asarray(row['queries_rc']), truth, args.frozen)
            scored = []
            for label, fit in zip(labels, row['fits']):
                accepted = fit['status'] == 'ok'
                error_mm = 1000*float(np.linalg.norm(np.subtract(fit['xyz_m'], label['xyz_m']))) if accepted and label['xyz_m'] else None
                error_px = float(np.linalg.norm(np.subtract(fit['target_rc'], label['target_rc']))) if accepted and label['target_rc'] else None
                scored.append(dict(**label, accepted=accepted, error_mm=error_mm, error_px=error_px, reason=fit.get('reason')))
            combined.extend(scored)
            model['cases'].append(dict(id=row['id'], asset=asset, points=scored, summary=summarize(scored), seconds=row['seconds']))
        model['summary'] = summarize(combined)
        result['models'].append(model)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps([{m['model']: m['summary']} for m in result['models']], indent=2))


if __name__ == '__main__':
    main()
