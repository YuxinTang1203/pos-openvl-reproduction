"""Construct the experiment-only overlay on a copy of the archived policy."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment', type=Path)
    parser.add_argument('tracker_source', type=Path, help='pyrualean source with the validated CoTracker adapter')
    args = parser.parse_args()
    source = args.experiment / 'source-fusion'
    overlay = args.experiment / 'source-tracker'
    shutil.copytree(source, overlay, symlinks=True)
    package = overlay / 'src/pyrualean'
    local = Path(__file__).resolve().parent
    shutil.copy2(local / 'observer.py', package / 'fusion_tracking_observer.py')
    shutil.copy2(local / 'dino_reseed.py', package / 'fusion_dino_reseed.py')
    shutil.copy2(args.tracker_source / 'cotracker_tracking.py', package / 'cotracker_tracking.py')
    # Copy the validated rigid-motion evidence function without bringing its
    # segmentation, active observation, or controller dependencies along.
    helpers = []
    for path, names in [('lift_tracking.py', {'point_motion'}),
                        ('sam3_grasp.py', {'projected_mask', 'iou', 'associate', 'expected_region'})]:
        code = (args.tracker_source / path).read_text()
        found = {item.name: ast.get_source_segment(code, item) for item in ast.parse(code).body
                 if isinstance(item, ast.FunctionDef) and item.name in names}
        assert found.keys() == names
        helpers.extend(found.values())
    (package / 'fusion_motion.py').write_text(
        'import cv2\nimport numpy as np\nfrom .hosts import robodojo_kinematics as kin\n\n\n'
        + '\n\n\n'.join(helpers) + '\n')
    integration = package / 'ablation_v17.py'
    original = integration.read_text()
    marker = "    harness._log('v17_ablation_configured', config=harness.provenance['v17_ablation'])\n"
    assert original.count(marker) == 1
    hook = '''    import os
    tracking_mode = os.environ.get('FUSION_TRACKING_MODE')
    if config['profile'] == 'fusion' and tracking_mode in ('tracker', 'tracker_dino'):
        from .fusion_tracking_observer import install
        install(kit, harness, use_dino=tracking_mode == 'tracker_dino')
'''
    integration.write_text(original.replace(marker, marker + hook))
    files = ('ablation_v17.py', 'cotracker_tracking.py', 'fusion_motion.py',
             'fusion_tracking_observer.py', 'fusion_dino_reseed.py')
    (args.experiment / 'tracker-overlay.json').write_text(json.dumps({
        name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in files}, indent=2) + '\n')


if __name__ == '__main__':
    main()
