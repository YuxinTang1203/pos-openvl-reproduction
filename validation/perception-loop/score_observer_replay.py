"""Score saved observer replay outputs after inference; never imported by policy."""
import argparse
import json
from pathlib import Path

import numpy as np
from score_live_correspondence import rows, unique_matches, score_match, summary
from score_mesh_correspondence import load_mesh


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--robodojo',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    report = json.loads(a.report.read_text())
    episode = Path(report['episode'])
    assert (episode/'result.json').exists()
    scored = json.loads((episode/'scored.json').read_text())
    label = scored['selected_offline']
    layout = json.loads((a.robodojo/'Assets/Eval_Layout/RoboDojo/arx_x5'/str(scored['eval_seed'])/f"{scored['task']}_{scored['layout']}.json").read_text())
    selected = next(item for group in layout['Rigid'].values() for item in group if item['label']==label)
    assert np.allclose(selected['scale'],1)
    mesh, provenance = load_mesh(a.robodojo/'Assets/Object/RoboDojo/Rigid'/selected['category']/f"{selected['category_idx']:05d}"/'object.usdz')
    truth = {f['step']:f for f in rows(episode/'bench/native-feedback-truth.jsonl')}
    for path in (episode/'openvl_visual').glob('visual_history_state*.json'):
        d = json.loads(path.read_text())
        step, value = d.get('environment_steps'), d.get('value')
        initial=(d.get('relation')=='cached_before_action_not_refreshed'
                 and step==0 and isinstance(value,dict) and value.get('step')==0)
        if (d.get('relation')=='returned_action_observation' or initial) and step in truth:
            assert all(np.allclose(value[arm]['joints'],truth[step]['joints'][arm],atol=1e-6) for arm in ('left','right'))
            truth[step]['grippers'] = {arm:value[arm]['gripper'] for arm in ('left','right')}
    result = dict(scope=__doc__,visibility='Mesh self-occlusion and robot proxy, not full-scene depth.',
                  source_report=str(a.report),asset=provenance,results={})
    for name, item in report['results'].items():
        points = []
        for fit, steps, cameras in unique_matches(item['packet']):
            value = score_match(mesh,label,[truth[s] for s in steps],cameras,fit)
            points.append(dict(**value,cameras=cameras,steps=steps,source_rc=fit['source_rc'],target_rc=fit['target_rc']))
        result['results'][name] = dict(summary=summary(points),points=points)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v['summary'] for k,v in result['results'].items()}))


if __name__=='__main__':
    main()
