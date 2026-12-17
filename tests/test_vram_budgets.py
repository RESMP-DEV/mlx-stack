import pytest  # ty: ignore[import-not-found]
import torch  # ty: ignore[import-not-found]
from mlx_gptq.calibrate import parse_vram_budgets, resolve_stash_device
from mlx_gptq.capture import Stash
from mlx_gptq.sequential import _solve_budget_gb


def test_single_budget_is_broadcast_to_all_devices():
    assert parse_vram_budgets("12", ["cuda:0", "cuda:1"]) == {
        "cuda:0": 12.0,
        "cuda:1": 12.0,
    }


def test_per_device_budgets_preserve_heterogeneous_capacity():
    assert parse_vram_budgets("4.2,18.6,83.4", ["cuda:0", "cuda:1", "cuda:2"]) == {
        "cuda:0": 4.2,
        "cuda:1": 18.6,
        "cuda:2": 83.4,
    }


def test_per_device_budget_count_must_match():
    with pytest.raises(ValueError, match="one comma-separated value per device"):
        parse_vram_budgets("4,8", ["cuda:0", "cuda:1", "cuda:2"])


def test_stash_device_auto_prefers_forward_cuda():
    assert resolve_stash_device("auto", ["cuda:0", "cuda:1"]) == "cuda:0"


def test_stash_device_auto_cpu_on_cpu():
    assert resolve_stash_device("auto", ["cpu"]) == "cpu"


def test_stash_device_explicit():
    assert resolve_stash_device("cuda:1", ["cuda:0", "cuda:1"]) == "cuda:1"


def test_stash_device_rejects_invalid_specs():
    with pytest.raises(ValueError, match="invalid --stash-device"):
        resolve_stash_device("gpu", ["cuda:0"])
    with pytest.raises(ValueError, match="unsupported --stash-device"):
        resolve_stash_device("meta", ["cuda:0"])


def test_stash_device_cuda_bounds():
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA is not available"):
            resolve_stash_device("cuda:0", ["cuda:0"])
        return
    assert resolve_stash_device("cuda", ["cuda:0"]) == "cuda:0"
    with pytest.raises(ValueError, match="out of range"):
        resolve_stash_device(
            f"cuda:{torch.cuda.device_count()}", ["cuda:0"]
        )


def test_solve_budget_reserves_resident_stashes():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    class DummyMgr:
        def __init__(self):
            self.stashes = {}

    mgr = DummyMgr()
    stash = Stash("x", 4, device=device)
    stash.chunks.append(torch.zeros(1024, 4, dtype=torch.bfloat16, device=device))
    mgr.stashes["x"] = stash
    mgr.stashes["x::all_inputs"] = stash  # shared stash counted once
    other = Stash("y", 4, device="cpu")
    other.chunks.append(torch.zeros(1024, 4, dtype=torch.bfloat16))
    mgr.stashes["y"] = other
    if device == "cpu":
        # Both stashes live on CPU.
        expected_reserved = 2 * 1024 * 4 * 2
    else:
        expected_reserved = 1024 * 4 * 2
    budget = _solve_budget_gb(4.0, mgr, device)
    assert pytest.approx(4.0 - expected_reserved / (1 << 30)) == budget
    assert budget >= 0.25


def test_solve_budget_never_exceeds_declared():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    class DummyMgr:
        def __init__(self):
            self.stashes = {}

    mgr = DummyMgr()
    stash = Stash("x", 4, device=device)
    stash.chunks.append(torch.zeros(1024, 4, dtype=torch.bfloat16, device=device))
    mgr.stashes["x"] = stash
    # Stash bytes exceed the declared budget: the result never exceeds it.
    assert _solve_budget_gb(1e-6, mgr, device) == 1e-6
    # Stash bytes push the remainder below the floor: clamped to 0.25 GB.
    assert _solve_budget_gb(0.25, mgr, device) == 0.25


def test_solve_budget_counts_fused_input_stashes():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    class DummyMgr:
        def __init__(self):
            self.stashes = {}
            self._fused_input_stashes = {}

    mgr = DummyMgr()
    stash = Stash("x", 4, device=device)
    stash.chunks.append(torch.zeros(1024, 4, dtype=torch.bfloat16, device=device))
    mgr.stashes["x"] = stash
    fused = Stash("x::all_inputs", 4, device=device)
    fused.chunks.append(torch.zeros(1024, 4, dtype=torch.bfloat16, device=device))
    mgr._fused_input_stashes["x"] = fused
    reserved = 2 * 1024 * 4 * 2
    assert pytest.approx(4.0 - reserved / (1 << 30)) == _solve_budget_gb(
        4.0, mgr, device
    )


def test_solve_budget_dedups_fused_input_stashes():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    class DummyMgr:
        def __init__(self):
            self.stashes = {}
            self._fused_input_stashes = {}

    mgr = DummyMgr()
    stash = Stash("x", 4, device=device)
    stash.chunks.append(torch.zeros(1024, 4, dtype=torch.bfloat16, device=device))
    mgr.stashes["x"] = stash
    mgr._fused_input_stashes["x"] = stash  # same object counted once
    reserved = 1024 * 4 * 2
    assert pytest.approx(4.0 - reserved / (1 << 30)) == _solve_budget_gb(
        4.0, mgr, device
    )
