from copy import deepcopy

from pyrualean.camera_evidence import select_camera_images


def image(camera, epoch=3, original=True, current=True):
    return dict(type='image', motion_epoch=epoch, current_eligible=current,
                openvl_source=dict(camera=camera, current_camera_pixels=current,
                                   is_original_camera_frame=original))


def test_head_only_pending_does_not_hide_current_wrist_pixels():
    evidence = {'wrist': image('left'), 'head0': image('head'), 'head1': image('head'),
                'head2': image('head'), 'head3': image('head')}
    before = deepcopy(evidence)
    pixels = {ref: ref.encode() for ref in evidence}
    result = select_camera_images(evidence, pixels, list(evidence)[1:], 3, 4)
    assert len(result) == 4
    assert ('wrist', b'wrist') in result
    assert ('head3', b'head3') in result
    assert evidence == before


def test_retention_never_promotes_old_or_annotated_or_unshown_images():
    evidence = {'old': image('left', epoch=2), 'crop': image('right', original=False),
                'historical': image('left', current=False), 'missing': image('other'),
                'head': image('head')}
    pixels = {ref: ref.encode() for ref in evidence if ref != 'missing'}
    assert select_camera_images(evidence, pixels, ['head'], 3, 4) == [('head', b'head')]
    assert select_camera_images(evidence, pixels, ['head'], 3, 0) == []


def test_latest_original_wins_and_budget_is_respected():
    evidence = {'left0': image('left'), 'head': image('head'), 'left1': image('left')}
    pixels = {ref: b'pixels' for ref in evidence}
    refs = [ref for ref, _ in select_camera_images(evidence, pixels, [], 3, 2)]
    assert refs == ['head', 'left1']
