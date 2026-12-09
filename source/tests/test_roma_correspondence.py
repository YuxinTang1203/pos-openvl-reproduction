"""Adapter geometry tests; learned-model accuracy is measured by frozen replay."""
import numpy as np
import pytest
import torch

from pyrualean.roma_correspondence import RoMaMatcher, region, rotate_pixels, alignment_turns
from tests.test_visible_correspondence import perspective_pair


class ExactPlaneModel:
    """Independent calibrated renderer of RoMa's documented dense output."""
    def __init__(self, views, crops, offsets, confidence=.9, reverse_error=0, target_turns=0):
        self.views, self.offsets = views, offsets
        self.original_shapes = [im.shape[:2] for im in crops]
        self.crops = [crops[0],np.rot90(crops[1],target_turns)]
        self.turns = [0,target_turns]
        self.confidence, self.reverse_error = confidence, reverse_error
        self.calls = 0

    def match(self, a, b, device):
        self.calls += 1
        n = 256
        ys, xs = np.mgrid[:n, :n]
        grid = np.stack([2*(xs+.5)/n-1, 2*(ys+.5)/n-1], axis=-1)
        halves = []
        for i, j in ((0, 1), (1, 0)):
            h, w = self.crops[i].shape[:2]
            rc = np.stack([(ys+.5)*h/n-.5, (xs+.5)*w/n-.5], axis=-1)
            rc = rotate_pixels(rc,(h,w),-self.turns[i])+self.offsets[i]
            rays = self.views[i].rays(rc[..., 0], rc[..., 1])
            points = self.views[i].pos + rays*((1-self.views[i].pos[2])/rays[..., 2])[..., None]
            r, c, _ = self.views[j].project(points)
            r, c = r-self.offsets[j][0], c-self.offsets[j][1]
            rc = rotate_pixels(np.stack([r,c],axis=-1),self.original_shapes[j],self.turns[j])
            r,c = rc[...,0],rc[...,1]
            if i == 1:
                c = c+self.reverse_error
            h2, w2 = self.crops[j].shape[:2]
            target = np.stack([2*(c+.5)/w2-1, 2*(r+.5)/h2-1], axis=-1)
            halves.append(np.concatenate([grid, target] if i == 0 else [target, grid], axis=-1))
        warp = torch.tensor(np.concatenate(halves, axis=1), dtype=torch.float32)
        return warp, torch.full((n, n*2), self.confidence)


def setup(cropped=True, scale=2.5, confidence=.9, reverse_error=0):
    views, images, masks, _, seed, expected = perspective_pair(scale=scale)
    crops, offsets = zip(*(region(im, mask, cropped) for im, mask in zip(images, masks)))
    model = ExactPlaneModel(views, crops, offsets, confidence, reverse_error)
    return RoMaMatcher(device='cpu', cropped=cropped, model=model), views, images, masks, seed, expected


@pytest.mark.parametrize('turns', [0,1,2,3])
def test_quarter_turn_coordinates_roundtrip_in_original_nonsquare_image(turns):
    image=np.arange(6*9).reshape(6,9)
    points=np.array([[0,0],[5,8],[2,7]])
    rotated=np.rot90(image,turns)
    moved=rotate_pixels(points,image.shape,turns)
    np.testing.assert_array_equal(rotated[tuple(moved.T)],image[tuple(points.T)])
    np.testing.assert_array_equal(rotate_pixels(moved,rotated.shape,-turns),points)


def test_roll_alignment_uses_camera_orientation_without_object_pose():
    from types import SimpleNamespace
    source=SimpleNamespace(rot=np.eye(3))
    for turns in range(4):
        angle=turns*np.pi/2
        target=SimpleNamespace(rot=np.array([[np.cos(angle),-np.sin(angle),0],
                                             [np.sin(angle),np.cos(angle),0],[0,0,1]]))
        assert alignment_turns(source,target)==turns


@pytest.mark.parametrize('cropped',[False,True])
@pytest.mark.parametrize('turns',[1,2,3])
def test_roll_aligned_matching_returns_original_pixels_and_world_geometry(cropped,turns):
    views,images,masks,_,seed,expected=perspective_pair(scale=2.5,roll=turns*90)
    crops,offsets=zip(*(region(im,mask,cropped) for im,mask in zip(images,masks)))
    selected=alignment_turns(*views)
    model=ExactPlaneModel(views,crops,offsets,target_turns=selected)
    matcher=RoMaMatcher(device='cpu',cropped=cropped,model=model,align_roll=True)
    fit=matcher.match(views,images,masks,seed)
    assert fit['status']=='ok',fit
    np.testing.assert_allclose(fit['target_rc'],views[1].project(expected)[:2],atol=.02)
    np.testing.assert_allclose(fit['xyz_m'],expected,atol=.0001)


@pytest.mark.parametrize('cropped', [True, False])
@pytest.mark.parametrize('scale', [1., 3.5])
def test_crop_and_scale_keep_calibrated_world_geometry(cropped, scale):
    matcher, views, images, masks, seed, expected = setup(cropped, scale)
    fit = matcher.match(views, images, masks, seed)
    assert fit['status'] == 'ok', fit
    assert np.linalg.norm(np.subtract(fit['xyz_m'], expected)) < .0001
    expected_rc = np.array(views[1].project(expected)[:2])
    assert np.linalg.norm(np.subtract(fit['target_rc'], expected_rc)) < .02
    matcher.match(views, images, masks, seed+[3, 2])
    assert matcher.model.calls == 1


@pytest.mark.parametrize('confidence,reverse_error,reason', [(.1, 0, 'weak_match'), (.9, 9, 'roundtrip_conflict')])
def test_unreliable_correspondence_is_not_a_world_measurement(confidence, reverse_error, reason):
    matcher, views, images, masks, seed, _ = setup(confidence=confidence, reverse_error=reverse_error)
    result = matcher.match(views, images, masks, seed)
    assert result['status'] == 'unknown' and result['reason'] == reason
    assert result.get('xyz_m') is None


def test_coincident_camera_does_not_create_depth():
    matcher, views, images, masks, seed, _ = setup(cropped=False)
    views = [views[0], views[0]]
    images, masks = [images[0]]*2, [masks[0]]*2
    matcher.model = ExactPlaneModel(views, images, [np.zeros(2), np.zeros(2)])
    fit = matcher.match(views, images, masks, seed)
    assert fit['status'] == 'unknown'
    assert not fit['actionable']


def test_confident_support_covers_a_surface_and_reuses_one_network_inference():
    matcher, views, images, masks, seed, expected = setup()
    points = np.array(matcher.support_seeds(views, images, masks))
    assert len(points) >= 12
    assert np.linalg.matrix_rank(points-points.mean(0)) == 2
    assert np.ptp(points, axis=0).min() > 50
    for point in points[:12]:
        fit = matcher.match(views, images, masks, point)
        assert fit['status'] == 'ok'
        assert abs(fit['xyz_m'][2]-1.) < .0001
    assert matcher.model.calls == 1


@pytest.mark.parametrize('fails', [False, True])
def test_roma_owns_its_precision_without_changing_sam3_settings(fails):
    matcher, views, images, masks, seed, _ = setup()
    original = matcher.model.match
    def checked(*args, **kwargs):
        assert torch.get_float32_matmul_precision() == 'highest'
        assert not torch.is_autocast_enabled('cpu')
        if fails:
            raise RuntimeError('inference failed')
        return original(*args, **kwargs)
    matcher.model.match = checked
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('high')
        with torch.autocast('cpu', dtype=torch.bfloat16):
            if fails:
                with pytest.raises(RuntimeError, match='inference failed'):
                    matcher.match(views, images, masks, seed)
            else:
                assert matcher.match(views, images, masks, seed)['status'] == 'ok'
            assert torch.is_autocast_enabled('cpu')
        assert torch.get_float32_matmul_precision() == 'high'
    finally:
        torch.set_float32_matmul_precision(previous)
