"""GPU ownership admission, keyed by physical UUID, never by free memory alone."""
import os
import subprocess

# Project AGENTS identifies these as resident model-service cards. An empty
# moment is not a release; explicit coordination is required before reuse.
RESIDENT_UUIDS={
    'GPU-e5aabee3-f710-bdda-3eec-9638ee78e870',
    'GPU-02cec457-47cc-7d3c-b353-7b9e118ca7f8',
    'GPU-8243dcba-720a-499e-5ddf-a53cbb512d70',
    'GPU-145620b5-e050-966b-437a-2688c5f38f8b',
}


def inventory():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=20,
    )
    cards = []
    for line in output.splitlines():
        uuid, free = line.split(",")
        cards.append({"uuid": uuid.strip(), "free_mib": int(free)})
    return cards


def can_start(gpu, *, released=(), min_free_mib=0):
    if gpu["uuid"] in RESIDENT_UUIDS and gpu["uuid"] not in released:
        return False
    return gpu["free_mib"] >= min_free_mib


def assert_visible_gpu_owned():
    expected = os.environ.get("PYRUA_ADMITTED_GPU_UUID")
    if not expected or not expected.startswith("GPU-") or os.environ.get("CUDA_VISIBLE_DEVICES") != expected:
        raise RuntimeError("GPU model requires one explicitly admitted physical UUID; no CPU fallback")
    return expected
