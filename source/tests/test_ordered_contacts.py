from unittest.mock import patch

import numpy as np

from pyrualean.ordered_contacts import FaceTravel, faces, plan


def test_tracks_selected_face_through_depression_and_release():
    image = np.zeros((200, 240, 3), np.uint8)
    image[75:96, 86:111] = [240, 72, 32]
    region, = faces(image)
    track = FaceTravel(image, region)
    for offset in (0, 1, 2, 3, 3, 1, 0):
        track.update(np.roll(image, offset, axis=0))
    assert track.peak() == 3
    assert track.values[-1] == 0


def test_plan_rejects_unknown_region_before_motion():
    image = np.zeros((100, 120, 3), np.uint8)
    step = {"op": "press", "id": 9, "count": 2}
    with patch("pyrualean.ordered_contacts.ask_image_json", return_value={"steps":[step]}):
        assert plan(image, [], "perform operation") == []
