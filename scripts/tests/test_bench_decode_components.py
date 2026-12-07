from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from scripts.bench_decode_components import (
    ComponentTimer,
    InstrumentedModule,
    TimeStore,
    TimingSample,
    bandwidth_split,
    build_parser,
    install_timers,
    main,
    merge_empty_caches,
    restore_timers,
    run_batch,
)


@dataclass
class FakeAttnCache:
    merged: int = 0

    @classmethod
    def merge(cls, caches):
        return cls(len(caches))


@dataclass
class FakeLayerCache:
    merged: int = 0

    @classmethod
    def merge(cls, caches):
        return cls(len(caches))


@dataclass
class FakeLayer:
    layer_type: str
    linear_attn: object | None = None
    self_attn: object | None = None
    mlp: object = None
    ple: object | None = None


@dataclass
class FakeInner:
    embed_tokens: object = None
    layers: list[FakeLayer] = None


@dataclass
class FakeModel:
    model: FakeInner
    lm_head: object = None
    calls: list[tuple[object, int]] = None

    def make_cache(self):
        return [FakeAttnCache(), FakeLayerCache()]

    def __call__(self, token, cache=None):
        self.calls.append((token, len(cache)))
        self.model.embed_tokens(token)
        for layer in self.model.layers:
            if layer.self_attn is not None:
                layer.self_attn(token)
            else:
                layer.linear_attn(token)
            if layer.ple is not None:
                layer.ple(token)
            layer.mlp(token)
        return self.lm_head(token)


def fake_model() -> FakeModel:
    layers = [
        FakeLayer("full", self_attn=lambda value: value),
        FakeLayer("linear", linear_attn=lambda value: value),
    ]
    for layer in layers:
        layer.mlp = lambda value: value
    return FakeModel(
        model=FakeInner(embed_tokens=lambda value: value, layers=layers),
        lm_head=lambda value: value,
        calls=[],
    )


def test_time_store_reports_and_resets() -> None:
    store = TimeStore("full_step")
    store.record(TimingSample(enqueue_s=0.002, sync_s=0.003, wall_s=0.005))
    store.record(TimingSample(enqueue_s=0.001, sync_s=0.001, wall_s=0.002))

    summary = store.summary()
    assert summary["calls"] == 2
    assert summary["total_ms"] == pytest.approx(7.0)
    assert summary["mean_ms"] == pytest.approx(3.5)
    assert summary["median_ms"] == pytest.approx(3.5)
    assert summary["max_ms"] == pytest.approx(5.0)

    store.reset()
    assert store.summary() == {
        "calls": 0,
        "total_ms": 0.0,
        "mean_ms": 0.0,
        "median_ms": 0.0,
        "p95_ms": 0.0,
        "max_ms": 0.0,
        "enqueue_total_ms": 0.0,
        "sync_total_ms": 0.0,
    }


def test_timer_syncs_each_component_and_counts_calls() -> None:
    samples = iter([10.0, 11.0, 16.0])

    def clock() -> float:
        return next(samples)

    syncs: list[bool] = []

    timer = ComponentTimer(clock=clock, synchronize=lambda: syncs.append(True))
    value = timer.measure("moe", lambda argument: argument * 2, 3)

    assert value == 6
    assert syncs == [True]
    assert timer.stores["moe"].calls == 1
    assert timer.stores["moe"].enqueue_s == pytest.approx(1.0)
    assert timer.stores["moe"].sync_s == pytest.approx(5.0)
    assert timer.stores["moe"].wall_s == pytest.approx(6.0)


def test_install_and_restore_do_not_mutate_model_state() -> None:
    model = fake_model()
    timer = ComponentTimer()
    installed = install_timers(model, timer)

    assert isinstance(model.model.embed_tokens, InstrumentedModule)
    assert isinstance(model.model.layers[0].self_attn, InstrumentedModule)
    assert isinstance(model.model.layers[1].linear_attn, InstrumentedModule)
    assert isinstance(model.model.layers[1].mlp, InstrumentedModule)
    assert isinstance(model.lm_head, InstrumentedModule)
    assert model.model.layers[1].ple is None

    restore_timers(installed)
    assert model.model.embed_tokens is not timer.stores
    assert callable(model.model.layers[0].self_attn)
    assert model.model.layers[1].ple is None


def test_merge_empty_caches_uses_batch_merge_layout() -> None:
    model = fake_model()
    cache = merge_empty_caches(model, 3)

    assert len(cache) == 2
    assert [entry.merged for entry in cache] == [3, 3]


def test_run_batch_reports_components_and_overhead() -> None:
    model = fake_model()
    ticks = iter(float(value) for value in range(10000))
    sync_count = 0

    def synchronize() -> None:
        nonlocal sync_count
        sync_count += 1

    report = run_batch(
        model,
        2,
        [11, 12, 13],
        warmup=2,
        iterations=3,
        synchronize=synchronize,
        clock=lambda: next(ticks),
        make_next_token=lambda batch: [17] * batch,
    )

    assert report["batch_size"] == 2
    assert report["full_step"]["calls"] == 3
    assert report["components"]["embedding_ple"]["calls"] == 3
    assert report["components"]["attention"]["calls"] == 3
    assert report["components"]["gdn_linear_attention"]["calls"] == 3
    assert report["components"]["moe"]["calls"] == 6
    assert report["components"]["lm_head"]["calls"] == 3
    assert report["overhead"]["idle_synchronize_api_ms"] >= 0.0
    assert report["overhead"]["component_synchronize_total_ms"] >= 0.0
    assert len(model.calls) == 6
    assert model.calls[0][0] == [11, 12]
    assert all(token == [17, 17] for token, _ in model.calls[3:])


def test_bandwidth_split_is_declared_arithmetic() -> None:
    split = bandwidth_split(
        25.0,
        bandwidth_bytes_per_step=5.168e9,
        bandwidth_gbps=819.0,
    )

    assert split["measured"] is False
    assert split["bandwidth_ms"] == pytest.approx(6.3101343101)
    assert split["overhead_ms"] == pytest.approx(18.6898656899)
    assert split["bandwidth_fraction"] == pytest.approx(0.2524053724)


def test_bandwidth_split_rejects_nonpositive_controls() -> None:
    with pytest.raises(ValueError, match="positive"):
        bandwidth_split(1.0, bandwidth_bytes_per_step=0.0, bandwidth_gbps=819.0)


def test_parser_defaults_and_output(tmp_path: Path) -> None:
    args = build_parser().parse_args(["--output", str(tmp_path / "report.json")])
    assert args.model.startswith("/Users/kearm/models/")
    assert args.batches == [1, 32]
    assert args.warmup == 5
    assert args.iters == 20
    assert args.prompt_length == 128
    assert args.output.endswith("report.json")
    assert args.dry_run is False


def test_invalid_batch_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--dry-run", "--batches", "0"])
    assert raised.value.code == 2


def test_dry_run_is_host_safe_and_reports_plan(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "artifact"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "vocab_size": 10}), encoding="utf-8"
    )

    original_import = __import__

    def fail_import(name, *args, **kwargs):
        if name == "mlx" or name.startswith("mlx."):
            raise AssertionError("dry run imported MLX")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fail_import)
    output = tmp_path / "plan.json"
    exit_code = main(
        [
            "--model",
            str(model),
            "--dry-run",
            "--output",
            str(output),
        ]
    )
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert payload["dry_run"] is True
    assert payload["artifact_modified"] is False
    assert payload["batches"] == [1, 32]
    assert payload["timing"]["component_boundary"] == "mx.synchronize"
    assert payload["fingerprint"]["config_sha256"]
