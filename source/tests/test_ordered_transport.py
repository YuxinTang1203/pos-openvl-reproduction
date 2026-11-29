from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pyrualean.ordered_transport import approach_feedback, opening_center, pixel


def test_plan_coordinate_convention_and_opening_binding():
    image = np.full((120,160,3),190,np.uint8)
    for x in (50,95):
        cv2.circle(image,(x,64),7,(12,12,12),-1)
    np.testing.assert_array_equal(pixel([1000,0],image.shape),[0,159])
    rc=opening_center(image,np.array([63,97]),np.ones(image.shape[:2],bool))
    assert np.linalg.norm(rc-[64,95])<1.5


def test_early_exit_restores_native_observer():
    before=lambda obs: None
    prim=SimpleNamespace(contact_frame=before)
    guard=SimpleNamespace(primitives=prim)
    with pytest.raises(RuntimeError):
        with approach_feedback(guard,"left",.82):
            assert prim.contact_slow_z==.82
            raise RuntimeError()
    assert prim.contact_frame is before and prim.contact_stop is None
