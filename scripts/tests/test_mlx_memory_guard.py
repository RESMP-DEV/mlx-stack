"""Offline unit tests for the MLX memory guard."""

from __future__ import annotations

import ctypes
import json
import struct
from pathlib import Path
from typing import Any

import pytest
import scripts.mlx_memory_guard as guard

Capture = pytest.CaptureFixture[str]
GB = guard.GB
MEMORY_BYTES = 128 * GB

PLE_TENSOR = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight"
WEIGHT_TENSOR = "model.layers.0.mlp.down_proj.weight"


def _write_safetensors(path: Path, tensors: dict[str, int]) -> None:
    """Write a safetensors file whose header declares the given tensor sizes."""
    header: dict[str, object] = {}
    offset = 0
    for name, size in tensors.items():
        header[name] = {
            "dtype": "F32",
            "shape": [size // 4],
            "data_offsets": [offset, offset + size],
        }
        offset += size
    blob = json.dumps(header).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(blob)))
        handle.write(blob)
        # Extend sparsely: the guard reads the header only, and a multi
        # gigabyte fixture must not cost real disk space.
        handle.truncate(8 + len(blob) + offset)


def _make_model(root: Path, tensors: dict[str, int], ple_enabled: bool) -> Path:
    """Create a fake model directory with one safetensors file and a config."""
    model = root / "model"
    model.mkdir()
    _write_safetensors(model / "model.safetensors", tensors)
    text_config: dict[str, object] = {"hidden_size": 1024}
    if ple_enabled:
        text_config["ple_backend"] = {"n_shards": 1, "rows_per_shard": 16}
    (model / "config.json").write_text(
        json.dumps({"architectures": ["Qwen4ForCausalLM"], "text_config": text_config}),
        encoding="utf-8",
    )
    return model


def _server(pid: int, model: str, gib: float) -> guard.ServerInfo:
    """Build a synthetic running server record."""
    return guard.ServerInfo(pid=pid, model=model, footprint_bytes=int(gib * GB))


def _patch_memory(
    monkeypatch: pytest.MonkeyPatch, total_bytes: int = MEMORY_BYTES
) -> None:
    """Pin the machine memory size the guard reads."""
    monkeypatch.setattr(guard, "read_total_memory_bytes", lambda: total_bytes)


def _patch_servers(
    monkeypatch: pytest.MonkeyPatch, servers: list[guard.ServerInfo]
) -> None:
    """Pin the running servers the guard discovers."""
    monkeypatch.setattr(guard, "collect_servers", lambda: list(servers))


class _FakeLibproc:
    """Stand-in for ``libproc`` that reports a fixed physical footprint."""

    def __init__(self, footprint: int) -> None:
        self.footprint = footprint
        self.calls: list[tuple[int, int]] = []

    def proc_pid_rusage(self, pid: int, flavor: int, pointer: Any) -> int:
        self.calls.append((pid, flavor))
        words = ctypes.cast(pointer, ctypes.POINTER(ctypes.c_uint64))
        words[guard.PHYS_FOOTPRINT_OFFSET // 8] = self.footprint
        return 0


def test_read_total_memory_bytes_reads_hw_memsize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_sysctl(name: str) -> int | None:
        return MEMORY_BYTES if name == "hw.memsize" else None

    monkeypatch.setattr(guard, "_sysctl_by_name", fake_sysctl)

    assert guard.read_total_memory_bytes() == MEMORY_BYTES


def test_resolve_budget_bytes_uses_fraction_of_total_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_memory(monkeypatch)

    assert guard.resolve_budget_bytes(None, 0.75) == int(96 * GB)
    assert guard.resolve_budget_bytes(10.0, 0.75) == int(10 * GB)


def test_physical_footprint_uses_proc_pid_rusage_flavor_4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeLibproc(24 * GB)
    monkeypatch.setattr(guard, "_load_libproc", lambda: fake)

    assert guard.physical_footprint_bytes(4242) == 24 * GB
    assert fake.calls == [(4242, 4)]


def test_estimate_model_counts_every_tensor_without_ple_backend(
    tmp_path: Path,
) -> None:
    tensors = {WEIGHT_TENSOR: 4 * GB, PLE_TENSOR: 8 * GB}
    model = _make_model(tmp_path, tensors, ple_enabled=False)

    estimate = guard.estimate_model(str(model))

    assert estimate.tensor_bytes == 12 * GB
    assert estimate.ple_bytes == 0
    assert estimate.resident_bytes == 12 * GB + int(1.5 * GB)


def test_estimate_model_subtracts_ple_bytes_when_ple_backend_is_set(
    tmp_path: Path,
) -> None:
    tensors = {WEIGHT_TENSOR: 4 * GB, PLE_TENSOR: 8 * GB}
    model = _make_model(tmp_path, tensors, ple_enabled=True)

    estimate = guard.estimate_model(str(model))

    assert estimate.ple_bytes == 8 * GB
    assert estimate.resident_bytes == 4 * GB + int(1.5 * GB)


def test_estimate_model_reads_shards_from_the_safetensors_index(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    _write_safetensors(model / "model-00001.safetensors", {WEIGHT_TENSOR: 2 * GB})
    _write_safetensors(model / "model-00002.safetensors", {PLE_TENSOR: 3 * GB})
    weight_map = {
        WEIGHT_TENSOR: "model-00001.safetensors",
        PLE_TENSOR: "model-00002.safetensors",
    }
    index = {"metadata": {"total_size": 5 * GB}, "weight_map": weight_map}
    (model / "model.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    (model / "config.json").write_text(
        json.dumps({"text_config": {}}), encoding="utf-8"
    )

    estimate = guard.estimate_model(str(model))

    assert estimate.tensor_bytes == 5 * GB
    assert estimate.ple_bytes == 0


def test_preflight_candidate_that_fits_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    model = _make_model(tmp_path, {WEIGHT_TENSOR: 4 * GB}, ple_enabled=False)
    _patch_memory(monkeypatch)
    _patch_servers(monkeypatch, [])

    code = guard.main(["--preflight", "--model", str(model)])

    captured = capsys.readouterr()
    assert code == 0
    assert "REFUSED" not in captured.err
    assert "4.00 GiB" in captured.out


def test_preflight_candidate_over_budget_exits_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    model = _make_model(tmp_path, {WEIGHT_TENSOR: 20 * GB}, ple_enabled=False)
    _patch_memory(monkeypatch)
    _patch_servers(monkeypatch, [])

    code = guard.main(["--preflight", "--model", str(model), "--budget-gb", "10"])

    captured = capsys.readouterr()
    assert code == 1
    assert "REFUSED" in captured.err
    assert "exceeds budget" in captured.err
    assert "21.50 GiB" in captured.out


def test_preflight_same_model_path_already_served_exits_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    model = _make_model(tmp_path, {WEIGHT_TENSOR: 4 * GB}, ple_enabled=False)
    _patch_memory(monkeypatch)
    _patch_servers(monkeypatch, [_server(94993, str(model), 22.46)])

    code = guard.main(["--preflight", "--model", str(model)])

    captured = capsys.readouterr()
    assert code == 1
    assert "already served" in captured.err
    assert "94993" in captured.err


def test_preflight_ple_model_fits_only_because_ple_bytes_are_subtracted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    tensors = {WEIGHT_TENSOR: 4 * GB, PLE_TENSOR: 8 * GB}
    model = _make_model(tmp_path, tensors, ple_enabled=True)
    _patch_memory(monkeypatch)
    _patch_servers(monkeypatch, [])

    code = guard.main(["--preflight", "--model", str(model), "--budget-gb", "10"])

    captured = capsys.readouterr()
    assert code == 0
    assert "REFUSED" not in captured.err
    assert "5.50 GiB" in captured.out


def test_preflight_without_ple_backend_is_refused_by_the_same_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    tensors = {WEIGHT_TENSOR: 4 * GB, PLE_TENSOR: 8 * GB}
    model = _make_model(tmp_path, tensors, ple_enabled=False)
    _patch_memory(monkeypatch)
    _patch_servers(monkeypatch, [])

    code = guard.main(["--preflight", "--model", str(model), "--budget-gb", "10"])

    captured = capsys.readouterr()
    assert code == 1
    assert "exceeds budget" in captured.err


def test_audit_single_server_within_budget_exits_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    _patch_memory(monkeypatch)
    _patch_servers(monkeypatch, [_server(94993, "/models/one", 22.46)])

    code = guard.main(["--audit"])

    captured = capsys.readouterr()
    assert code == 0
    assert "REFUSED" not in captured.err
    assert "22.46 GiB" in captured.out


def test_audit_two_servers_over_budget_exits_one(
    monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    servers = [
        _server(94993, "/models/one", 64.31),
        _server(96001, "/models/two", 34.47),
    ]
    _patch_memory(monkeypatch)
    _patch_servers(monkeypatch, servers)

    code = guard.main(["--audit", "--budget-gb", "64"])

    captured = capsys.readouterr()
    assert code == 1
    assert "94993" in captured.out
    assert "96001" in captured.out
    assert "64.31 GiB" in captured.out
    assert "34.47 GiB" in captured.out
    assert "98.78 GiB" in captured.out
    assert "exceeds budget" in captured.err


def test_audit_duplicate_model_path_exits_one(
    monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    servers = [_server(1, "/models/same", 10.0), _server(2, "/models/same", 10.0)]
    _patch_memory(monkeypatch)
    _patch_servers(monkeypatch, servers)

    code = guard.main(["--audit"])

    captured = capsys.readouterr()
    assert code == 1
    assert "served by multiple pids" in captured.err


def test_exec_refuses_to_run_the_command_when_the_budget_is_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    model = _make_model(tmp_path, {WEIGHT_TENSOR: 20 * GB}, ple_enabled=False)
    sentinel = tmp_path / "ran"
    _patch_memory(monkeypatch)
    _patch_servers(monkeypatch, [])
    monkeypatch.setattr(
        guard.os,
        "execv",
        lambda *args: pytest.fail("the command must not run after a refusal"),
    )

    argv = [
        "--exec",
        "--model",
        str(model),
        "--budget-gb",
        "10",
        "--",
        "touch",
        str(sentinel),
    ]
    code = guard.main(argv)

    captured = capsys.readouterr()
    # Exit 0 on refusal so a launchd KeepAlive job stops instead of
    # restart-looping while the memory is still committed.
    assert code == 0
    assert "command not executed" in captured.err
    assert not sentinel.exists()


def test_exec_replaces_the_process_when_the_preflight_is_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_model(tmp_path, {WEIGHT_TENSOR: 4 * GB}, ple_enabled=False)
    recorded: list[tuple[str, list[str]]] = []
    _patch_memory(monkeypatch)
    _patch_servers(monkeypatch, [])
    monkeypatch.setattr(
        guard.os, "execv", lambda path, args: recorded.append((path, list(args)))
    )

    argv = ["--exec", "--model", str(model), "--", "mlx_lm.server"]
    code = guard.main(argv)

    assert code == 0
    assert recorded == [("mlx_lm.server", ["mlx_lm.server"])]


def test_missing_model_path_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    _patch_memory(monkeypatch)
    _patch_servers(monkeypatch, [])

    code = guard.main(["--preflight", "--model", str(tmp_path / "absent")])

    captured = capsys.readouterr()
    assert code == 1
    assert "not a directory" in captured.err
