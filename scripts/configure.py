"""Generate PyRUA baseline, fusion, and fusion with multiview geometry configs."""
import argparse
import json
import shutil
import shlex
from pathlib import Path

import yaml
from pyrualean.migrations import validate_migration

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--benchmark', type=Path, help='RoboDojo root containing XPolicyLab')
parser.add_argument('--variant', choices=['baseline', 'fusion', 'multiview', 'part-grounding', 'part-grounding-dinov2',
                                         'outcome-verification', 'precision-execution',
                                         'mug-active-view', 'mug-restage', 'interaction-recovery', 'perception-loop',
                                         'gaph'], default='fusion')
parser.add_argument('--mast3r-repo', type=Path, help='Local MASt3R checkout for the multiview variant')
parser.add_argument('--mast3r-checkpoint', type=Path, help='Local MASt3R checkpoint file or directory')
parser.add_argument('--dinov2-assets', type=Path, help='Local pretrained-transfer directory for DINOv2 part grounding')
parser.add_argument('--dinov2-device', choices=['cpu', 'cuda'], default='cuda')
parser.add_argument('--correspondence-backend', choices=['legacy', 'roma'], default='legacy',
                    help='Perception-loop matcher; RoMa retains its official DINOv2 backbone')
parser.add_argument('--temporal-tracking', action='store_true',
                    help='Enable experimental CoTracker3 continuous observations in perception-loop')
parser.add_argument('--gaph-profile', default='full_hybrid',
                    choices=['fast', 'l1', 'l2', 'full_hybrid', 'm0', 'm1', 'm2',
                             'no-roma', 'no-view', 'no-reuse'])
parser.add_argument('--gaph-registry', type=Path)
args = parser.parse_args()
if (args.correspondence_backend != 'legacy' or args.temporal_tracking) and args.variant != 'perception-loop':
    parser.error('Matcher selection and temporal tracking require --variant perception-loop')
if args.variant == 'multiview':
    if not args.mast3r_repo or not (args.mast3r_repo / 'mast3r/model.py').is_file():
        parser.error('--variant multiview requires --mast3r-repo pointing to the MASt3R checkout')
    if not args.mast3r_checkpoint or not args.mast3r_checkpoint.exists():
        parser.error('--variant multiview requires an existing --mast3r-checkpoint')
if args.variant == 'baseline':
    config = {'kind': 'baseline'}
    policy_name = 'PyRUA_Baseline'
    output_name = 'runtime-resolved-baseline.json'
else:
    config = json.loads((ROOT / 'source/integrations/migrations/general_harness/ablation_fusion.json').read_text())
    config['openvl']['config'] = str(ROOT / 'source/integrations/migrations/openvl/capabilities_visual.yml')
    policy_name = 'PyRUA_Reproduction'
    output_name = 'runtime-resolved.json'
    if args.variant == 'gaph':
        profile = args.gaph_profile
        registry = (args.gaph_registry or ROOT / 'validation/perception-loop/gaph-registry.json').resolve()
        config['gaph'] = dict(local=profile not in ('m0', 'no-roma'),
                              active_view=profile not in ('m0', 'm1', 'no-view'),
                              reuse=profile not in ('m0', 'm1', 'm2', 'no-reuse'),
                              recipes=profile in ('l1', 'full_hybrid'),
                              online=profile in ('l2', 'full_hybrid'),
                              roma_device=args.dinov2_device)
        if config['gaph']['recipes']:
            config['gaph']['registry'] = str(registry)
        policy_name = 'PyRUA_GAPH_' + profile.replace('-', '_')
        output_name = f'runtime-resolved-gaph-{profile}.json'
    if args.variant == 'outcome-verification':
        config['outcome_verification'] = True
        policy_name = 'PyRUA_OutcomeVerification'
        output_name = 'runtime-resolved-outcome-verification.json'
    if args.variant == 'precision-execution':
        config.update(outcome_verification=True, precision_execution=True, precision_active_view=True,
                      contact_execution=True)
        policy_name = 'PyRUA_PrecisionExecution'
        output_name = 'runtime-resolved-precision-execution.json'
    if args.variant in ('mug-active-view', 'mug-restage'):
        config.update(outcome_verification=True, mug_active_view=True,
                      mug_restage=args.variant == 'mug-restage')
        policy_name = 'PyRUA_MugRestage' if config['mug_restage'] else 'PyRUA_MugActiveView'
        output_name = f'runtime-resolved-{args.variant}.json'
    if args.variant == 'interaction-recovery':
        config.update(outcome_verification=True, interaction_recovery=True, scene_adaptation=True)
        policy_name = 'PyRUA_InteractionRecovery'
        output_name = 'runtime-resolved-interaction-recovery.json'
    if args.variant == 'part-grounding':
        weights = ROOT / 'assets/multiview/molmo2-er'
        if not (weights / 'model.safetensors.index.json').is_file():
            parser.error('Local Molmo2-ER weights required')
        config['part_weights'] = str(weights)
        policy_name = 'PyRUA_PartGrounding'
        output_name = 'runtime-resolved-part-grounding.json'
    if args.variant in ('part-grounding-dinov2', 'perception-loop'):
        assets = (args.dinov2_assets or ROOT / 'assets/pretrained-transfer').resolve()
        use_roma = args.variant == 'perception-loop' and args.correspondence_backend == 'roma'
        if not use_roma and not all((assets / f).is_file() for f in (
            'map-verified.safetensors', 'torch/hub/facebookresearch_dinov2_main/hubconf.py',
        )):
            parser.error('DINOv2 part grounding requires the local MapAnything checkpoint and DINOv2 checkout')
        config.update(part_dinov2_device=args.dinov2_device, outcome_verification=True,
                      precision_execution=True, precision_active_view=True, contact_execution=True)
        if not use_roma:
            config['part_dinov2_assets'] = str(assets)
        policy_name = 'PyRUA_PartGroundingDINOv2'
        output_name = 'runtime-resolved-part-grounding-dinov2.json'
        if args.variant == 'perception-loop':
            config.update(interaction_recovery=True, scene_adaptation=True, interaction_loop=True,
                          active_perception={'memory': True, 'view_selection': True, 'max_age_steps': 64},
                          correspondence_backend=args.correspondence_backend, temporal_tracking=args.temporal_tracking)
            policy_name = 'PyRUA_PerceptionLoop'
            output_name = 'runtime-resolved-perception-loop.json'
            if use_roma:
                policy_name += 'RoMa'
                output_name = 'runtime-resolved-perception-loop-roma.json'
            if args.temporal_tracking:
                policy_name += 'Tracking'
                output_name = output_name.removesuffix('.json') + '-tracking.json'
    if args.variant == 'multiview':
        config = {
            'kind': 'v36_mast3r_auto',
            'condition': 'M',
            'pos': config['pos'],
            'openvl': config['openvl'],
            'mast3r': {
                'repo': str(args.mast3r_repo.resolve()),
                'checkpoint': str(args.mast3r_checkpoint.resolve()),
                'device': 'cuda:0',
            },
        }
        policy_name = 'PyRUA_Multiview'
        output_name = 'runtime-resolved-multiview.json'
validate_migration(config)
# Check the destination before writing or copying anything.
destination = None
if args.benchmark:
    benchmark = args.benchmark.resolve()
    if not (benchmark / 'XPolicyLab/setup_policy_server.py').is_file():
        raise SystemExit('Expected a provisioned RoboDojo/XPolicyLab benchmark')
    destination = benchmark / 'XPolicyLab/policy' / policy_name
    if destination.exists():
        raise SystemExit('Refuse overwrite: ' + str(destination))
output = ROOT / 'configs' / output_name
output.write_text(json.dumps(config, indent=2) + '\n')
print('Generated', output)
if destination:
    shutil.copytree(ROOT / 'source/integrations/xpolicylab/PyRUA_Lean', destination)
    deployment = yaml.safe_load((destination / 'deploy.yml').read_text())
    deployment.update(policy_name=policy_name, migration=config,
                      result_dir=str(ROOT / 'outputs' / args.variant))
    (destination / 'deploy.yml').write_text(yaml.safe_dump(deployment, sort_keys=False))
    if args.variant == 'part-grounding':
        script = destination / 'setup_eval_policy_server.sh'
        deps = shlex.quote(str(ROOT / 'assets/multiview/molmo-deps'))
        script.write_text(script.read_text().replace('exec env ', 'export PYTHONPATH=' + deps + '"${PYTHONPATH:+:$PYTHONPATH}"\nexec env ', 1))
    print('Installed policy', destination)
