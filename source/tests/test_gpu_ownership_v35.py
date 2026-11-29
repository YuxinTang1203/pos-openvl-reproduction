import pytest
from pyrualean.gpu_ownership_v35 import RESIDENT_UUIDS, can_start, assert_visible_gpu_owned


def test_shared_card_can_start_with_existing_process():
    card = {"uuid": "GPU-test", "free_mib": 9000, "processes": [{"uid": None}]}
    assert can_start(card)
    assert not can_start(card, min_free_mib=10000)


def test_resident_service_card_needs_explicit_release():
    card = {"uuid": next(iter(RESIDENT_UUIDS)), "free_mib": 24000}
    assert not can_start(card)
    assert can_start(card, released=[card["uuid"]])


def test_logical_device_must_map_to_exact_admitted_uuid(monkeypatch):
    monkeypatch.setenv("PYRUA_ADMITTED_GPU_UUID", "GPU-test")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="physical UUID"):
        assert_visible_gpu_owned()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test")
    assert assert_visible_gpu_owned() == "GPU-test"
