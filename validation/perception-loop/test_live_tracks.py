import numpy as np

from score_live_tracks import resolve_anchor, material_error, event_anchor


def test_bootstrap_uses_recorded_original_pixel_and_active_point_order():
    event=dict(reference_step=4,before_step=9,camera='cam_head',
        reference_pixels_rc=[[12,17],[23,29]],tracked_ids=['bootstrap:8','bootstrap:2'])
    assert event_anchor(event,1,[])==(4,[23,29])


def test_material_ids_resolve_original_side_pixel_and_ignore_later_packets():
    packet=dict(step=7,evidence_id='0123456789abcdef',source={'constraints':[
        dict(status='ok',cameras=['other','camera'],source_rc=[3,4],target_rc=[8,9])]})
    token='instance-1:0123456789ab:0'
    assert resolve_anchor([packet,packet],token,'camera',8)==(7,[8,9])
    assert resolve_anchor([packet],token,'camera',6) is None
    assert resolve_anchor([packet],'instance-1:selection:ca:camera:0','camera',8) is None


def test_multiple_objects_with_unlogged_role_id_mapping_are_not_guessed():
    packet=dict(step=7,evidence_id='0123456789abcdef',source={'constraints':[
        dict(status='ok',cameras=['camera'],source_rc=[3,4])]},destination={'constraints':[{}]})
    assert resolve_anchor([packet],'instance-2:0123456789ab:0','camera',8) is None


def test_motion_error_follows_the_same_material_point_not_a_surface_neighbor(monkeypatch):
    import score_live_tracks as module
    from types import SimpleNamespace
    point=np.array([0.,0.,1.])
    monkeypatch.setattr(module,'camera_view',lambda *args:SimpleNamespace(pos=np.zeros(3),rays=lambda *args:point))
    monkeypatch.setattr(module,'hits',lambda *args:point[None])
    first=dict(orientations={'obj':[1,0,0,0]},positions={'obj':[0,0,0]})
    current=dict(orientations={'obj':[1,0,0,0]},positions={'obj':[.05,0,0]})
    assert material_error(None,'obj',first,current,'camera',[10,20],[.05,0,1])==0
    assert np.isclose(material_error(None,'obj',first,current,'camera',[10,20],[.06,0,1]),10)
