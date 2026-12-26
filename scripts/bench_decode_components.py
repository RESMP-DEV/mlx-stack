#!/usr/bin/env python3
"""Component wall-clock profile for a directly loaded MLX decode step.

The benchmark reads the checkpoint through ``mlx_lm.utils.load_model``; it does
not contact a server or write to the artifact.  Calls to token/PLE embedding,
full attention, GDN/linear attention, MoE, and ``lm_head`` are individually
bounded by ``mx.synchronize()`` so their wall time is observable without Metal
GPU-event support.  The same instruments also produce a full-step wall time
and an uninstrumented residual.

MLX is imported only in the Metal execution path.  ``--dry-run`` is host-safe
and validates the artifact configuration and benchmark plan without loading
weights or importing MLX.

Examples::

    python scripts/bench_decode_components.py --dry-run
    python scripts/bench_decode_components.py --batches 1 32 --iters 20
    python scripts/bench_decode_components.py --output decode-components.json

The bandwidth split is an explicit arithmetic control, not a measured byte
counter.  The default uses the prior Qwen4 MXFP4 active-weight sweep of 5.168
GB per step at 819 GB/s (about 6.31 ms).  For the separately reported B=32
bandwidth window of about 6.71 ms, override the bytes:
``--bandwidth-bytes-per-step 5.495e9``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

DEFAULT_MODEL = "/Users/kearm/models/Qwen4-35B-A3B-MLX-GPTQ-MXFP4"
DEFAULT_MLX_LM = "/Users/kearm/mlx-lm"
DEFAULT_BANDWIDTH_BYTES = 5.168e9
DEFAULT_BANDWIDTH_GBPS = 819.0


class SyncFunction(Protocol):
    def __call__(self) -> None: ...


@dataclass
class TimingSample:
    enqueue_s: float
    sync_s: float
    wall_s: float


@dataclass
class TimeStore:
    label: str
    calls: int = 0
    enqueue_s: float = 0.0
    sync_s: float = 0.0
    wall_s: float = 0.0
    max_s: float = 0.0
    walls: list[float] = field(default_factory=list)

    def record(self, sample: TimingSample) -> None:
        self.calls += 1
        self.enqueue_s += sample.enqueue_s
        self.sync_s += sample.sync_s
        self.wall_s += sample.wall_s
        self.max_s = max(self.max_s, sample.wall_s)
        self.walls.append(sample.wall_s)

    def reset(self) -> None:
        self.calls = 0
        self.enqueue_s = 0.0
        self.sync_s = 0.0
        self.wall_s = 0.0
        self.max_s = 0.0
        self.walls.clear()

    def summary(self) -> dict[str, int | float]:
        walls = self.walls
        return {
            "calls": self.calls,
            "total_ms": self.wall_s * 1000.0,
            "mean_ms": (self.wall_s / self.calls * 1000.0) if self.calls else 0.0,
            "median_ms": statistics.median(walls) * 1000.0 if walls else 0.0,
            "p95_ms": _percentile(walls, 0.95) * 1000.0,
            "max_ms": self.max_s * 1000.0,
            "enqueue_total_ms": self.enqueue_s * 1000.0,
            "sync_total_ms": self.sync_s * 1000.0,
        }


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


class ComponentTimer:
    """Measure enqueue and synchronized-completion time for one call."""

    def __init__(
        self,
        clock: Callable[[], float] = time.perf_counter,
        synchronize: SyncFunction = lambda: None,
    ) -> None:
        self.clock = clock
        self.synchronize = synchronize
        self.stores = {
            name: TimeStore(name)
            for name in (
                "embedding_ple",
                "attention",
                "gdn_linear_attention",
                "moe",
                "lm_head",
                "full_step",
            )
        }

    def measure(
        self,
        label: str,
        function: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        started = self.clock()
        result = function(*args, **kwargs)
        enqueued = self.clock()
        self.synchronize()
        completed = self.clock()
        self.stores[label].record(
            TimingSample(
                enqueue_s=enqueued - started,
                sync_s=completed - enqueued,
                wall_s=completed - started,
            )
        )
        return result

    def reset(self) -> None:
        for store in self.stores.values():
            store.reset()


@dataclass
class InstrumentedModule:
    target: Any
    timer: ComponentTimer
    label: str

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.timer.measure(self.label, self.target, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.target, name)


def install_timers(
    model: Any,
    timer: ComponentTimer,
) -> list[tuple[Any, str, Any]]:
    """Attach timing proxies without changing model parameters or code."""

    installed: list[tuple[Any, str, Any]] = []

    def install(owner: Any, attribute: str, label: str) -> None:
        target = getattr(owner, attribute, None)
        if target is None:
            return
        installed.append((owner, attribute, target))
        setattr(owner, attribute, InstrumentedModule(target, timer, label))

    inner = model.model
    install(inner, "embed_tokens", "embedding_ple")
    for layer in inner.layers:
        install(layer, "self_attn", "attention")
        install(layer, "linear_attn", "gdn_linear_attention")
        install(layer, "mlp", "moe")
        install(layer, "ple", "embedding_ple")
    install(model, "lm_head", "lm_head")
    return installed


def restore_timers(installed: Iterable[tuple[Any, str, Any]]) -> None:
    for owner, attribute, target in installed:
        setattr(owner, attribute, target)


def merge_empty_caches(model: Any, batch_size: int) -> list[Any]:
    """Build the `(B, 1)` cache layout used by mlx-lm batch decoding."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    sequence_caches = [model.make_cache() for _ in range(batch_size)]
    return [
        sequence_caches[0][index].merge([cache[index] for cache in sequence_caches])
        for index in range(len(sequence_caches[0]))
    ]


def _prefill(
    model: Any, cache: list[Any], prompt: Any, synchronize: SyncFunction
) -> None:
    model(prompt, cache=cache)
    synchronize()


def _idle_sync_seconds(synchronize: SyncFunction, clock: Callable[[], float]) -> float:
    started = clock()
    synchronize()
    return clock() - started


def run_batch(
    model: Any,
    batch_size: int,
    prompt_tokens: Sequence[int],
    *,
    warmup: int,
    iterations: int,
    synchronize: SyncFunction,
    clock: Callable[[], float] = time.perf_counter,
    make_next_token: Callable[[int], Any] | None = None,
    prompt_array: Any | None = None,
) -> dict[str, Any]:
    if batch_size < 1 or warmup < 1 or iterations < 1:
        raise ValueError("batch_size, warmup, and iterations must be positive")
    if len(prompt_tokens) < 2:
        raise ValueError("prompt_tokens must contain at least two ids")

    cache = merge_empty_caches(model, batch_size)
    prefill_input = prompt_array if prompt_array is not None else prompt_tokens[:-1]
    _prefill(model, cache, prefill_input, synchronize)

    timer = ComponentTimer(clock=clock, synchronize=synchronize)
    installed = install_timers(model, timer)
    idle_sync_s = _idle_sync_seconds(synchronize, clock)
    next_token_factory = make_next_token or (
        lambda batch_size: [[prompt_tokens[-1]] * batch_size]
    )
    try:
        for _ in range(warmup):
            timer.measure(
                "full_step",
                model,
                next_token_factory(batch_size),
                cache=cache,
            )
        timer.reset()

        for _ in range(iterations):
            token = next_token_factory(batch_size)
            timer.measure("full_step", model, token, cache=cache)
    finally:
        restore_timers(installed)

    component_names = [
        "embedding_ple",
        "attention",
        "gdn_linear_attention",
        "moe",
        "lm_head",
    ]
    components = {name: timer.stores[name].summary() for name in component_names}
    full_step = timer.stores["full_step"].summary()
    dispatch_s = sum(timer.stores[name].enqueue_s for name in component_names)
    component_sync_s = sum(timer.stores[name].sync_s for name in component_names)
    calls = sum(timer.stores[name].calls for name in component_names)
    gpu_wait_s = component_sync_s - idle_sync_s * calls
    return {
        "batch_size": batch_size,
        "warmup": warmup,
        "iterations": iterations,
        "prompt_tokens": len(prompt_tokens),
        "full_step": full_step,
        "components": components,
        "overhead": {
            "instrumented_dispatch_host_ms": dispatch_s * 1000.0,
            "uninstrumented_host_ms": max(
                0.0,
                (timer.stores["full_step"].wall_s - dispatch_s - component_sync_s)
                * 1000.0,
            ),
            "idle_synchronize_api_ms": idle_sync_s * 1000.0,
            "component_synchronize_total_ms": component_sync_s * 1000.0,
            "gpu_wait_within_component_sync_ms": gpu_wait_s * 1000.0,
            "host_sync_api_estimate_ms": idle_sync_s * calls * 1000.0,
        },
    }


def bandwidth_split(
    full_step_ms: float,
    *,
    bandwidth_bytes_per_step: float,
    bandwidth_gbps: float,
) -> dict[str, float | bool | str]:
    if full_step_ms <= 0 or bandwidth_bytes_per_step <= 0 or bandwidth_gbps <= 0:
        raise ValueError("step time, bandwidth bytes, and bandwidth must be positive")
    bandwidth_ms = bandwidth_bytes_per_step / (bandwidth_gbps * 1.0e6)
    overhead_ms = max(0.0, full_step_ms - bandwidth_ms)
    return {
        "measured": False,
        "formula": "bandwidth_ms = declared_step_bytes / (declared_gbps * 1e6)",
        "bandwidth_bytes_per_step": bandwidth_bytes_per_step,
        "bandwidth_gbps": bandwidth_gbps,
        "bandwidth_ms": bandwidth_ms,
        "overhead_ms": overhead_ms,
        "bandwidth_fraction": bandwidth_ms / full_step_ms,
        "overhead_fraction": overhead_ms / full_step_ms,
    }


def _artifact_fingerprint(model_path: Path) -> dict[str, str]:
    config_path = model_path / "config.json"
    payload = config_path.read_bytes()
    return {
        "config_sha256": hashlib.sha256(payload).hexdigest(),
        "config_bytes": str(len(payload)),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Time a directly loaded MLX decode step by model component.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Host-safe plan: bench_decode_components.py --dry-run\n"
            "Metal measurement: bench_decode_components.py --batches 1 32 "
            "--warmup 5 --iters 20 --output decode-components.json\n"
            "B=32 bandwidth-window override: add "
            "--bandwidth-bytes-per-step 5.495e9\n"
            "The script reads the checkpoint directly and never contacts the "
            "local MLX server."
        ),
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="checkpoint directory")
    parser.add_argument(
        "--mlx-lm-path",
        default=DEFAULT_MLX_LM,
        help="checkout inserted on sys.path for the pinned mlx-lm fork",
    )
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[1, 32],
        help="decode batch sizes to benchmark",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument(
        "--bandwidth-bytes-per-step",
        type=float,
        default=DEFAULT_BANDWIDTH_BYTES,
        help="declared bytes for the bandwidth split (default: 5.168e9)",
    )
    parser.add_argument(
        "--bandwidth-gbps",
        type=float,
        default=DEFAULT_BANDWIDTH_GBPS,
        help="declared peak bandwidth for the split (default: 819)",
    )
    parser.add_argument(
        "--output",
        default="-",
        help="JSON output path, or '-' for stdout",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the plan without importing MLX or reading weights",
    )
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not Path(args.model).is_dir():
        parser.error(f"model directory does not exist: {args.model}")
    if any(batch < 1 for batch in args.batches):
        parser.error("--batches-must-be-positive")
    if args.warmup < 1 or args.iters < 1 or args.prompt_length < 2:
        parser.error("--warmup, --iters must be positive and --prompt-length >= 2")
    if args.bandwidth_bytes_per_step <= 0 or args.bandwidth_gbps <= 0:
        parser.error("bandwidth bytes and GB/s must be positive")


def _write_output(path: str, report: dict[str, Any]) -> None:
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if path == "-":
        sys.stdout.write(payload)
        return
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(payload, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    model_path = Path(args.model).expanduser().resolve()
    fingerprint = _artifact_fingerprint(model_path)
    plan = {
        "schema_version": 1,
        "artifact": str(model_path),
        "fingerprint": fingerprint,
        "batches": args.batches,
        "warmup": args.warmup,
        "iterations": args.iters,
        "prompt_length": args.prompt_length,
        "seed": args.seed,
        "mlx_lm_path": str(Path(args.mlx_lm_path).expanduser().resolve()),
        "timing": {
            "clock": "time.perf_counter",
            "component_boundary": "mx.synchronize",
        },
    }

    if args.dry_run:
        _write_output(
            args.output,
            {
                **plan,
                "dry_run": True,
                "artifact_modified": False,
                "note": "host-safe plan only; no weights or MLX module loaded",
            },
        )
        return 0

    mlx_lm_path = Path(args.mlx_lm_path).expanduser().resolve()
    if str(mlx_lm_path) not in sys.path:
        sys.path.insert(0, str(mlx_lm_path))

    import mlx.core as mx
    from mlx_lm.utils import load_model

    def synchronize() -> None:
        mx.synchronize()

    with (model_path / "config.json").open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    text_config = config.get("text_config", config)
    vocab_size = int(text_config.get("vocab_size", 0))
    if vocab_size <= 1:
        raise ValueError("artifact config has no usable vocab_size")
    eos = text_config.get("eos_token_id", [])
    excluded = {int(value) for value in eos} if isinstance(eos, list) else {int(eos)}
    token_pool = [value for value in range(1, vocab_size) if value not in excluded]
    rng = random.Random(args.seed)
    prompt = [rng.choice(token_pool) for _ in range(args.prompt_length)]

    started = time.perf_counter()
    model, loaded_config = load_model(Path(model_path), lazy=False)
    load_seconds = time.perf_counter() - started
    batch_reports: list[dict[str, Any]] = []
    try:
        for batch_size in args.batches:
            batch_prompt = mx.array([prompt[:-1]] * batch_size)

            def make_token(batch_size: int, token: int = prompt[-1]) -> Any:
                return mx.array([[token]] * batch_size)

            batch_reports.append(
                run_batch(
                    model,
                    batch_size,
                    prompt,
                    warmup=args.warmup,
                    iterations=args.iters,
                    synchronize=synchronize,
                    prompt_array=batch_prompt,
                    make_next_token=make_token,
                )
            )
    finally:
        close = getattr(model, "close", None)
        if callable(close):
            close()

    for batch_report in batch_reports:
        batch_report["bandwidth_split"] = bandwidth_split(
            float(batch_report["full_step"]["mean_ms"]),
            bandwidth_bytes_per_step=args.bandwidth_bytes_per_step,
            bandwidth_gbps=args.bandwidth_gbps,
        )

    report = {
        **plan,
        "dry_run": False,
        "artifact_modified": False,
        "model_type": loaded_config.get("model_type"),
        "load_seconds": load_seconds,
        "results": batch_reports,
        "non_claims": {
            "bandwidth_split": (
                "derived from CLI-declared bytes and bandwidth, not from a GPU "
                "byte counter"
            ),
            "dispatch": (
                "enqueue time includes Python and host-side model code in "
                "addition to kernel submission"
            ),
            "sync": (
                "component sync time includes GPU completion; host API cost is "
                "estimated by an idle synchronize calibration"
            ),
        },
    }
    _write_output(args.output, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
