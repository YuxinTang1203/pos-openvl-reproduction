import numpy as np
from pyrualean.semantic_lift import classify


def test_grasp_confirmation_needs_distinct_hypotheses_and_no_stationary_vote():
    stationary = np.array([[12.0, 20.0], [30.0, 50.0], [0.0, 0.0]])
    lifted = stationary + np.array([[0.0, -18.0], [0.0, -25.0], [0.0, -1.0]])
    delta = np.array([0.0, 0.0, 0.10])
    assert classify([lifted[0], None, None], stationary, lifted, delta)["status"] == "confirmed"
    assert (
        classify([lifted[0], stationary[1], None], stationary, lifted, delta)["status"] == "unknown"
    )
    assert classify([None, None, lifted[2]], stationary, lifted, delta)["status"] == "unknown"
    assert classify(list(lifted), stationary, lifted, delta * 0.1)["status"] == "unknown"
