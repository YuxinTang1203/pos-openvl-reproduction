import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pytest
from adapters import pixel_to_normalized, normalized_to_pixel
from common import inside, seeds, classify_tracks, evaluate_matches, lk_track
from gpu_run import inventory
from pyrualean.dinov2_cube import Dinov2CubeLocator


def test_subpixel_and_last_pixel_normalization_roundtrip():
    xy = np.array([[0., 0.], [639., 479.], [174.23, 0.51]])
    np.testing.assert_allclose(normalized_to_pixel(pixel_to_normalized(xy, (480, 640)), (480, 640)), xy, atol=1e-12)


def test_mask_seeds_and_invalid_coordinates():
    mask = np.zeros((20, 20), bool)
    mask[4:16, 5:15] = True
    q = seeds(mask)
    assert inside(mask, q).all()
    assert len(np.unique(q, axis=0)) == len(q)
    assert len(seeds(mask, limit=1)) == 1
    assert len(seeds(np.zeros_like(mask))) == 0
    assert not inside(mask, [[np.nan, 5], [100, 6], [-3, 7]]).any()
    with pytest.raises(ValueError):
        seeds(mask, anchor=[0, 0])


@pytest.mark.parametrize('visible_count,carry_count,holding,expected', [
    (4, 4, True, 'unknown'), (8, 8, True, 'confirmed'),
    (8, 4, True, 'unknown'), (8, 0, True, 'wrong_object'),
    (8, 0, False, 'empty'), (8, 8, False, 'unknown')])
def test_occlusion_and_conflicting_motion_abstain(visible_count, carry_count, holding, expected):
    rest = np.zeros((8, 2))
    carry = rest + [20, 0]
    xy = np.zeros((2, 8, 2))
    xy[-1, :carry_count] = carry[:carry_count]
    visible = np.ones((2, 8), bool)
    visible[-1, visible_count:] = False
    assert classify_tracks(xy, visible, rest, carry, close_holding=holding, post_holding=holding)['status'] == expected


def test_unknown_pid_owner_stays_unknown():
    xml = '<nvidia_smi_log><gpu><uuid>GPU-test</uuid><processes><process_info><pid>7</pid><type>C+G</type></process_info></processes></gpu></nvidia_smi_log>'
    def missing(pid):
        raise FileNotFoundError(pid)
    assert inventory(xml, missing)[0]['processes'][0]['uid'] is None


def test_existing_job_lock_is_not_a_free_gpu_between_subprocesses(tmp_path):
    import fcntl
    from gpu_run import unreserved
    assert unreserved('GPU-test',tmp_path)
    with (tmp_path/'GPU-test').open('a') as held:
        fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not unreserved('GPU-test',tmp_path)
    assert unreserved('GPU-test',tmp_path)


def test_pair_lease_survives_shell_and_sequential_child_checks(tmp_path):
    import subprocess,os
    from gpu_run import acquire,unreserved
    lease=acquire('GPU-test',tmp_path)
    try:
        for _ in range(2):
            env=dict(os.environ,LEASE_TEST_FD=str(lease.fileno()),LEASE_TEST_DIR=str(tmp_path),
                PYTHONPATH=str(Path(__file__).parent))
            code="import os;from gpu_run import acquire;f=acquire('GPU-test',os.environ['LEASE_TEST_DIR'],int(os.environ['LEASE_TEST_FD']));assert f is not None;f.close()"
            subprocess.run(['bash','-c','exec "$1" -c "$2"','lease-test',sys.executable,code],
                env=env,pass_fds=(lease.fileno(),),check=True)
            assert not unreserved('GPU-test',tmp_path)
        with pytest.raises(ValueError):
            (tmp_path/'GPU-other').touch()
            acquire('GPU-other',tmp_path,lease.fileno())
    finally:
        lease.close()
    assert unreserved('GPU-test',tmp_path)


def test_default_device_preserves_cpu():
    assert Dinov2CubeLocator(Path('.')).device == 'cpu'


def test_missing_target_mask_cannot_produce_position():
    camera = dict(shape=[40, 40], intrinsic_matrix=[[30, 0, 20], [0, 30, 20], [0, 0, 1]], extrinsic_matrix=np.eye(4).tolist())
    packet = dict(mask_a=np.ones((40, 40), bool), masks_b=np.zeros((0, 40, 40), bool))
    result = evaluate_matches(dict(cameras=[camera, camera], table_z_m=.765), packet, [[20, 20]], [[20, 20]], [1], [0])[0]
    assert result['reason'] == 'no_target_candidate_support'
    assert result['xyz_m'] is None


def test_lk_translation_synthetic_is_not_a_benchmark():
    import cv2
    rng = np.random.default_rng(4)
    first = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    first = cv2.GaussianBlur(first, (5, 5), 1)
    after = cv2.warpAffine(first, np.array([[1, 0, 2], [0, 1, 1]], np.float32), (256, 256))
    query = np.array([[96, 96], [160, 160]], np.float32)
    xy, valid = lk_track(np.array([first, after]), query)
    assert valid[-1].all()
    np.testing.assert_allclose(xy[-1] - xy[0], [[2, 1], [2, 1]], atol=.2)


def test_dense_identity_grid_sampling_has_no_half_pixel_offset():
    torch = pytest.importorskip('torch')
    from adapters import sample_matches
    h, w = 12, 16
    rows, cols = np.mgrid[:h, :w]
    warp = torch.tensor(pixel_to_normalized(np.stack([cols, rows], -1), (h, w)), dtype=torch.float32)[None]
    confidence = torch.ones((1, h, w, 1))
    queries = np.array([[0, 0], [11, 15], [2.3, 5.4]], np.float32)
    rc, certainty, cycle = sample_matches((warp, warp, confidence, confidence), queries, (h, w), (h, w))
    np.testing.assert_allclose(rc, queries, atol=2e-6)
    assert (cycle < 2e-6).all() and (certainty == 1).all()


def test_encode_uses_encoder_device():
    torch = pytest.importorskip('torch')
    from pyrualean.dinov2_cube import encode
    class Stub(torch.nn.Module):
        def __init__(self, device):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1, device=device))
        def forward_features(self, pixels):
            assert pixels.device == self.weight.device
            n = pixels.shape[-2] // 14 * (pixels.shape[-1] // 14)
            return {'x_prenorm': torch.ones((1, n + 1, 4), device=pixels.device)}
    for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        rc, features = encode(Stub(device), np.zeros((28, 42, 3), np.uint8))
        assert rc.shape == (6, 2) and features.shape == (6, 4)
        assert features.device.type == device


def test_gpu_auto_admission_excludes_foreign_unknown_and_own_compute():
    from gpu_run import idle
    assert idle({'processes': []}, 1000)
    assert idle({'processes': [{'uid': 1000, 'type': 'G'}]}, 1000)
    for uid, kind in ((1001,'G'), (None,'G'), (1000,'C'), (1000,'C+G'), (1000,'unknown')):
        assert not idle({'processes': [{'uid': uid, 'type': kind}]}, 1000)
