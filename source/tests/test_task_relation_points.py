import pytest

from pyrualean.task_relations import observe_task_relations


@pytest.mark.parametrize("reply", [
    {"mouth": [382, 449], "rim": [472, 381]},
    {"points": {"mouth": [382, 449], "rim": [472, 381]}},
    {"points": [{"name": "mouth", "xy": [382, 449]}, {"key": "rim", "point": [472, 381]}]},
])
def test_pour_points_survive_response_formats(reply):
    result = observe_task_relations("pour", "bottle and cup", lambda prompt: reply)
    assert result["points"] == {"mouth": [382, 449], "rim": [472, 381]}
    assert result["displacements"] == [{"from": "mouth", "to": "rim", "delta_xy": [90, -68]}]


def test_flat_reply_still_rejects_invalid_or_missing_points():
    result = observe_task_relations("hang", "right cup", lambda prompt: {"handle": [None], "body": [-1, 35]})
    assert result["points"] == {}
    assert "handle" in result["unresolved"]
