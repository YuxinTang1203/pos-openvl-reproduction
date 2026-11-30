import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from tests.test_openvl_locate_candidate import configured
from pyrualean.ablation_v17 import build_harness,validate_options
from pyrualean.interaction_state import InteractionState

@pytest.mark.parametrize('stage',['shadow','geometry','views','servo','relations'])
def test_native_install_and_progress_handoff(configured,monkeypatch,stage):
    _,_,_,robo,kit,adapter,_=configured
    import pyrualean.openvl_routed as routed
    monkeypatch.setattr(routed,'OpenVLRoutedAdapter',lambda *a,**kw:adapter)
    root=Path(__file__).resolve().parents[2]
    config=json.loads((root/'validation/perception-v2'/('config-'+stage+'.json')).read_text())
    config['openvl']['config']=str(root/'source/integrations/migrations/openvl/capabilities_visual.yml')
    validate_options(config)
    harness=build_harness(kit,config,'Pick up the selected block')
    loop=harness.interaction_recovery.loop
    assert loop.belief is harness.interaction_recovery.scene.belief
    loop.current=InteractionState('selected','lift',{'relation':'lift'}, {}, None)
    loop.publish('integration_probe')
    context=harness.decision_context()
    assert ('perception_progress' in context)==(stage!='shadow')
    assert ('Read perception_progress' in harness.prompt())==(stage=='relations')
    if stage=='relations':
        from pyrualean.perception_belief import relation_monitor
        monitor=relation_monitor(loop.belief,loop.current)
        with pytest.raises(RuntimeError):
            robo.acknowledge_interaction()
        for step,name in enumerate(monitor.predicates):
            monitor.observe(name,step,supported=True,source='rgb_geometry')
        assert robo.acknowledge_interaction()['acknowledged']
