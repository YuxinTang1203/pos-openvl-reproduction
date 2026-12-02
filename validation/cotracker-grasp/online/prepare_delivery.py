"""Freeze one source for camera-retention off/on; both use CoTracker3."""
import argparse,hashlib,json,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--patch',type=Path,required=True);p.add_argument('--helper',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
for name in ('source','validation'):
 shutil.copytree(a.source/name,a.out/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','results','outputs'))
subprocess.run(['patch','--dry-run','--forward','--batch','-p1','-i',str(a.patch)],cwd=a.out,check=True)
subprocess.run(['patch','--forward','--batch','-p1','-i',str(a.patch)],cwd=a.out,check=True)
shutil.copy2(a.helper,a.out/'source/src/pyrualean/camera_evidence.py')
shutil.copy2(a.source/'cases.json',a.out/'cases.json')
f=a.out/'validation/perception-loop/paired.py';s=f.read_text();anchor='    import pyrualean.lift_tracking as loaded_tracker\n';assert s.count(anchor)==1
s=s.replace(anchor,'''    import pyrualean.pos_harness as loaded_pos
    import pyrualean.camera_evidence as loaded_camera
    expected_camera=Path(os.environ['PYRUA_INTERACTION_SOURCE']).resolve()
    assert expected_camera in Path(loaded_pos.__file__).resolve().parents
    camera_dest=Path(sys.argv[sys.argv.index('--out')+1])
    write(camera_dest/'loaded-camera-evidence.json',dict(
        enabled=os.environ.get('PYRUA_RETAIN_CAMERA_EVIDENCE')=='1',
        pos_path=loaded_pos.__file__,pos_sha256=hashlib.sha256(Path(loaded_pos.__file__).read_bytes()).hexdigest(),
        helper_path=loaded_camera.__file__,helper_sha256=hashlib.sha256(Path(loaded_camera.__file__).read_bytes()).hexdigest()))
'''+anchor,1);f.write_text(s)
(a.out/'delivery-protocol.json').write_text(json.dumps(dict(reference=str(a.source),scope='CoTracker3 fixed, current per-camera evidence retention off/on, common public pregrasp setup and 600s budget. No automatic success or review bypass.',helper_sha256=hashlib.sha256(a.helper.read_bytes()).hexdigest()),indent=2))
