import numpy as np

from pyrualean.hosts.robodojo_sight import View
from pyrualean.placed_geometry import measure_silhouettes
from pyrualean.sam3_grasp import projected_mask


def camera(center, offset):
    pose = np.eye(4)
    backward = np.asarray(offset) / np.linalg.norm(offset)
    right = np.cross([0., 0., 1.], backward)
    right /= np.linalg.norm(right)
    pose[:3, :3] = np.column_stack((right, np.cross(backward, right), backward))
    pose[:3, 3] = center + offset
    return View([[280., 0., 120.], [0., 280., 120.], [0., 0., 1.]], pose, (240, 240))


def test_recovers_both_bounds_at_a_free_height():
    center = np.array([-.3, -.1, .872])
    angles = np.linspace(0., 2. * np.pi, 96, endpoint=False)
    rim = np.column_stack((.018 * np.cos(angles), .018 * np.sin(angles), np.zeros_like(angles)))
    cylinder = center + np.concatenate((rim + [0., 0., -.027], rim + [0., 0., .027]))
    observations = []
    for offset in ([.1, -.4, .27], [-.19, .01, .075], [.13, .15, .08]):
        view = camera(center, offset)
        mask = projected_mask(view, cylinder)
        observations.append((view, mask, np.zeros(view.shape, dtype=bool)))

    # The release prediction is only a search region, not a height measurement.
    estimate = measure_silhouettes(observations, center + [.008, -.009, -.022], .067)
    np.testing.assert_allclose(estimate["center_xyz_m"], center, atol=.004)
    np.testing.assert_allclose(estimate["silhouette_z_span_m"],
                               center[2] + np.array([-.027, .027]), atol=.006)
    assert measure_silhouettes(observations[:1], center, .067) is None
    assert measure_silhouettes([observations[0]] * 2, center, .067) is None


def test_textureless_object_does_not_invent_plane_height():
    from pyrualean.placed_geometry import measure_textured_plane
    center = np.array([0., 0., .8])
    rgb = np.zeros((240, 240, 3), dtype=np.uint8)
    mask = np.ones((240, 240), dtype=bool)
    result = measure_textured_plane([(camera(center, np.array([.2, -.2, .3])), mask, rgb),
                                    (camera(center, np.array([-.2, -.2, .3])), mask, rgb)])
    assert result['status'] == 'unknown'
    assert 'surface_z_m' not in result


def test_local_contact_uses_matched_surface_not_the_assumed_height():
    import cv2
    from pyrualean.placed_geometry import measure_contact_patch
    rng = np.random.default_rng(53)
    texture = cv2.GaussianBlur(rng.integers(0, 256, (320, 320), dtype=np.uint8), (5, 5), 0)
    center = np.array([0., 0., .83])
    samples = []
    for offset in (np.array([.03, -.10, .15]), np.array([.10, -.10, .15])):
        v = camera(center, offset)
        v = View([[500, 0, 240], [0, 500, 240], [0, 0, 1]], v.pose, (480, 480))
        rr, cc = np.indices(v.shape)
        xy, valid = v.on_plane(rr.ravel(), cc.ravel(), center[2])
        mask = (valid & (np.abs(xy[:, 0]) < .035) & (np.abs(xy[:, 1]) < .035)).reshape(v.shape)
        maps = [((xy[:, i] / .07 + .5) * 319).reshape(v.shape).astype(np.float32) for i in (0, 1)]
        gray = cv2.remap(texture, *maps, cv2.INTER_LINEAR)
        samples.append((v, mask, np.repeat(gray[..., None], 3, axis=2)))
    seed = center + [0, 0, -.01]
    result = measure_contact_patch(samples, seed)
    assert result['status'] == 'measured'
    assert abs(result['xyz_m'][2] - center[2]) < .001
    assert result['center_updated'] is False
    assert measure_contact_patch(samples[:1], seed)['status'] == 'unknown'
    assert measure_contact_patch([(v, m, np.zeros_like(im)) for v, m, im in samples], seed)['status'] == 'unknown'
    wrong = rng.integers(0, 256, samples[1][2].shape, dtype=np.uint8)
    assert measure_contact_patch([samples[0], (*samples[1][:2], wrong)], seed)['status'] == 'unknown'


def test_instance_reassociation_preserves_static_shape_but_rejects_competing_histories():
    from pyrualean.interaction_state import InstanceGeometry
    center = np.array([0., 0., .8])
    points = center + np.array([[-.02,-.02,0],[.02,-.02,0],[.02,.02,0],[-.02,.02,0]])
    view = camera(center, np.array([.1,-.2,.3]))
    mask = projected_mask(view, points)
    memory = InstanceGeometry()
    first = memory.bind(0, 'head', mask)
    geometry = dict(center_xyz=center,top_z=.8,width_m=.04,length_m=.04)
    measured = dict(views=2,height_m=.035,kind='prism',match=.9)
    memory.observe(first,0,measured,geometry,surface=points)
    assert memory.bind(1,'head',mask,view=view) == first
    second = memory.bind(0,'different',mask)
    memory.observe(second,0,measured,geometry,surface=points)
    assert memory.bind(2,'head',mask,view=view) not in (first,second)


def test_hull_diagnostics_distinguish_missing_views():
    diagnostics = {}
    assert measure_silhouettes([], [0, 0, .8], .1, diagnostics=diagnostics) is None
    assert diagnostics['reason'] == 'insufficient_views'


def test_plane_sweep_recovers_metric_surface_without_support_height():
    from pyrualean.placed_geometry import measure_plane_sweep
    center = np.array([0., 0., .83])
    samples = []
    for offset in (np.array([.10, -.18, .3]), np.array([.22, -.18, .3])):
        view = camera(center, offset)
        rr, cc = np.indices(view.shape)
        xy, valid = view.on_plane(rr.ravel(), cc.ravel(), center[2])
        mask = (valid & (np.abs(xy[:,0])<.04) & (np.abs(xy[:,1])<.04)).reshape(view.shape)
        gray = (128 + 35*np.sin(xy[:,0]*430) + 40*np.cos(xy[:,1]*370)
                + 25*np.sin((xy[:,0]+xy[:,1])*290)).reshape(view.shape).astype(np.uint8)
        rgb = np.repeat(gray[...,None], 3, axis=2)
        samples.append((view, mask, rgb))
    result = measure_plane_sweep(samples, .85)
    assert result['status'] == 'measured'
    assert abs(result['surface_z_m']-.83) <= .002
