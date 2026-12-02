"""Regression: applying inside an enclosing Git checkout must not skip the patch."""
import json
from pathlib import Path
import subprocess,sys


def test_nested_repository_freeze_really_applies_runtime_patch(tmp_path):
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    baseline=tmp_path/'existing';source=baseline/'source/src/pyrualean';source.mkdir(parents=True)
    (source/'lift_tracking.py').write_text("old = 'baseline'\n")
    for name in ('perception-loop','interaction-recovery','failure-replay','pretrained-transfer','transfer-study'):
        (baseline/'validation'/name).mkdir(parents=True)
    runner=baseline/'validation/perception-loop'
    (runner/'compare_versions.py').write_text("""def lane():
            cmd = [sys.executable, '-u', str(ROOT/'validation/perception-loop/paired.py'), '--policy',
                '--out', 'unused']
""")
    (runner/'paired.py').write_text('def policy():\n    return None\n')
    patch=tmp_path/'runtime.patch'
    patch.write_text("""--- a/source/src/pyrualean/lift_tracking.py
+++ b/source/src/pyrualean/lift_tracking.py
@@ -1 +1 @@
-old = 'baseline'
+def choose_preclose_view(): return None
--- /dev/null
+++ b/source/src/pyrualean/cotracker_tracking.py
@@ -0,0 +1 @@
+backend = 'cotracker3'
""")
    out=tmp_path/'nested/online-study'
    subprocess.run([sys.executable,str(Path(__file__).with_name('prepare.py')),
                    '--baseline',str(baseline),'--out',str(out),'--patch',str(patch)],check=True)
    assert (out/'source/src/pyrualean/cotracker_tracking.py').exists()
    assert 'choose_preclose_view' in (out/'source/src/pyrualean/lift_tracking.py').read_text()
    assert (source/'lift_tracking.py').read_text()=="old = 'baseline'\n"
    provenance=json.loads((out/'source-provenance.json').read_text())
    assert provenance['patched_sha256']!=provenance['baseline_sha256']
    assert 'loaded-tracker.json' in (out/'validation/perception-loop/paired.py').read_text()
