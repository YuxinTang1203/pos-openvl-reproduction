"""Independent mesh scoring for frozen static-track reconstruction candidates."""
import argparse
import json
from pathlib import Path

import numpy as np
from score_live_tracks import material_error, summarize
from score_live_correspondence import rows
from score_mesh_correspondence import load_mesh


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--robodojo',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report=json.loads(a.report.read_text());manifest=report['manifest']
    episode=Path(manifest['episode']);assert (episode/'result.json').exists()
    scored=json.loads((episode/'scored.json').read_text());label=scored['selected_offline']
    layout=json.loads((a.robodojo/'Assets/Eval_Layout/RoboDojo/arx_x5'/str(scored['eval_seed'])/f"{scored['task']}_{scored['layout']}.json").read_text())
    selected=next(item for group in layout['Rigid'].values() for item in group if item['label']==label)
    assert np.allclose(selected['scale'],1)
    mesh,provenance=load_mesh(a.robodojo/'Assets/Object/RoboDojo/Rigid'/selected['category']/f"{selected['category_idx']:05d}"/'object.usdz')
    truth={f['step']:f for f in rows(episode/'bench/native-feedback-truth.jsonl')}
    start,end=manifest['native_steps'][0],manifest['native_steps'][-1]
    result=dict(scope=__doc__,source_report=str(a.report),asset=provenance,
        validation_threshold_px=4,methods={})
    for name,fits in report['methods'].items():
        points=[];validated=[]
        for i,fit in enumerate(fits):
            if fit['status']!='ok':continue
            error=material_error(mesh,label,truth[start],truth[fit.get('end_step',end)],manifest['camera'],fit['query_rc'],fit['xyz_m'])
            residual=fit.get('heldout_reprojection_p90_px')
            point=dict(query_index=fit.get('query_index',i),error_mm=error,query_rc=fit['query_rc'],
                       reprojection_p90_px=residual)
            points.append(point)
            if residual is not None and residual<=4:validated.append(point)
        methods=[(name,points)]
        if any('heldout_reprojection_p90_px' in fit for fit in fits):
            methods.append((name+'_validated',validated))
        for method,selected_points in methods:
            result['methods'][method]=dict(total_queries=report.get('query_count',len(fits)),
                summary=summarize(selected_points),points=selected_points)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v['summary'] for k,v in result['methods'].items()}))


if __name__=='__main__':main()
