#!/usr/bin/env python3
"""Durable memory guard for MLX model servers on macOS.

The guard answers one question before a model server starts: does adding this
model copy still fit inside the machine's memory budget?

Three modes:

``--audit``
    Report every running ``mlx_lm.server`` process with its physical
    footprint and model path, then the summed total.  Exit 1 when the total
    exceeds the budget or when two servers serve the same model path.

``--preflight --model PATH``
    Estimate the resident footprint of the candidate model from its
    safetensors headers and ``config.json``, add it to the running total, and
    exit 1 when the projection exceeds the budget or when a running server
    already serves that model path.

``--exec -- COMMAND...``
    Run the preflight and, when it is safe, ``os.execv`` the command.  A
    refusal prints the numbers and exits 1 without running the command.

Sizes are binary gigabytes throughout (1 GiB = 2**30 bytes).  The default
budget is 0.75 of ``hw.memsize``.

The process surface uses libproc through ``ctypes``: ``proc_listpids`` to
enumerate processes, ``sysctl(KERN_PROCARGS2)`` for the argument vector, and
``proc_pid_rusage`` flavor 4 (``rusage_info_v4_t``) for the physical
footprint.  A ``ps`` path is kept as a fallback for hosts where libproc is
unavailable.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import os
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

GB = 1024**3
DEFAULT_BUDGET_FRACTION = 0.75
OVERHEAD_MARGIN_GB = 1.5
PLE_TENSOR_MARKER = ".ngram_embedding.shards."

CTL_KERN = 1
KERN_PROCARGS2 = 49
PROC_ALL_PIDS = 1
RUSAGE_INFO_V4 = 4

# ``proc_pid_rusage`` writes the whole ``rusage_info_v4_t`` for the requested
# flavor.  Measured on macOS 15 that structure is 296 bytes, so the call gets a
# 512 byte buffer; a smaller one overflows the heap and crashes the process.
RUSAGE_BUFFER_SIZE = 512
# Byte offset of ``ri_phys_footprint`` inside ``rusage_info_v0_t``, the first
# member of every later flavor.
PHYS_FOOTPRINT_OFFSET = 72

_libproc_cache: Any = None
_libproc_loaded = False
_libc_cache: Any = None
_libc_loaded = False


class GuardError(RuntimeError):
    """A refusal or an unusable input that the guard reports verbatim."""


@dataclass(frozen=True)
class ServerInfo:
    """One running ``mlx_lm.server`` process."""

    pid: int
    model: str
    footprint_bytes: int


@dataclass(frozen=True)
class ModelEstimate:
    """Estimated resident footprint of a candidate model directory."""

    model_path: str
    tensor_bytes: int
    ple_bytes: int
    overhead_bytes: int

    @property
    def resident_bytes(self) -> int:
        return self.tensor_bytes - self.ple_bytes + self.overhead_bytes


def format_bytes(value: float) -> str:
    """Render a byte count as binary gigabytes."""
    return f"{value / GB:.2f} GiB"


def normalize_path(path: str) -> str:
    """Normalise a filesystem path so two spellings of one path compare equal."""
    if not path:
        return ""
    expanded = os.path.expanduser(path)
    try:
        return os.path.realpath(os.path.normpath(expanded))
    except OSError:
        return os.path.normpath(expanded)


def _load_libproc() -> Any:
    """Return a cached ``libproc`` handle, or ``None`` when unavailable."""
    global _libproc_cache, _libproc_loaded
    if not _libproc_loaded:
        _libproc_loaded = True
        try:
            library = ctypes.util.find_library("proc") or "libproc.dylib"
            _libproc_cache = ctypes.CDLL(library, use_errno=True)
        except OSError:
            _libproc_cache = None
    return _libproc_cache


def _load_libc() -> Any:
    """Return a cached ``libc`` handle, or ``None`` when unavailable."""
    global _libc_cache, _libc_loaded
    if not _libc_loaded:
        _libc_loaded = True
        try:
            library = ctypes.util.find_library("c") or "libc.dylib"
            _libc_cache = ctypes.CDLL(library, use_errno=True)
        except OSError:
            _libc_cache = None
    return _libc_cache


def _sysctl_by_name(name: str) -> int | None:
    """Read an integer ``sysctl`` value by name, or ``None`` when unreadable."""
    libc = _load_libc()
    if libc is None:
        return None
    value = ctypes.c_uint64(0)
    size = ctypes.c_size_t(ctypes.sizeof(value))
    try:
        rc = libc.sysctlbyname(
            name.encode("utf-8"),
            ctypes.byref(value),
            ctypes.byref(size),
            None,
            0,
        )
    except (AttributeError, OSError):
        return None
    if rc != 0:
        return None
    return int(value.value)


def read_total_memory_bytes() -> int:
    """Return the machine's physical memory in bytes (``hw.memsize``)."""
    value = _sysctl_by_name("hw.memsize")
    if value:
        return value
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        page_count = os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return 0
    if page_size > 0 and page_count > 0:
        return int(page_size) * int(page_count)
    return 0


def physical_footprint_bytes(pid: int) -> int | None:
    """Return the physical footprint of a pid, or ``None`` when unreadable.

    Uses ``proc_pid_rusage`` flavor 4, whose ``ri_phys_footprint`` field is
    the memory the kernel charges against the process.
    """
    libproc = _load_libproc()
    if libproc is None:
        return _footprint_bytes_ps(pid)
    buffer = ctypes.create_string_buffer(RUSAGE_BUFFER_SIZE)
    try:
        rc = libproc.proc_pid_rusage(pid, RUSAGE_INFO_V4, ctypes.pointer(buffer))
    except (AttributeError, OSError):
        return _footprint_bytes_ps(pid)
    if rc != 0:
        return None
    return read_phys_footprint(buffer.raw)


def read_phys_footprint(raw: bytes) -> int | None:
    """Read ``ri_phys_footprint`` out of a ``proc_pid_rusage`` buffer."""
    if len(raw) < PHYS_FOOTPRINT_OFFSET + 8:
        return None
    chunk = raw[PHYS_FOOTPRINT_OFFSET : PHYS_FOOTPRINT_OFFSET + 8]
    return int.from_bytes(chunk, "little")


def _footprint_bytes_ps(pid: int) -> int | None:
    """Fallback footprint read: resident size from ``ps``, in bytes."""
    output = _run_ps(["-p", str(pid), "-o", "rss="])
    if not output:
        return None
    try:
        return int(output.strip().split()[0]) * 1024
    except (IndexError, ValueError):
        return None


def _run_ps(args: list[str]) -> str:
    """Run ``ps`` and return stdout, or an empty string on any failure."""
    try:
        completed = subprocess.run(
            ["ps", *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout


def _list_pids() -> list[int]:
    """Enumerate running process ids."""
    libproc = _load_libproc()
    if libproc is not None:
        try:
            size = 1 << 21
            buffer = ctypes.create_string_buffer(size)
            count = libproc.proc_listpids(PROC_ALL_PIDS, 0, buffer, size)
        except (AttributeError, OSError):
            count = 0
        if count > 0:
            raw = buffer.raw[:count]
            pids = []
            for offset in range(0, len(raw) - 3, 4):
                pid = int.from_bytes(raw[offset : offset + 4], "little")
                if pid > 0:
                    pids.append(pid)
            return pids
    pids = []
    for line in _run_ps(["-axo", "pid="]).splitlines():
        try:
            pids.append(int(line.strip()))
        except ValueError:
            continue
    return pids


def _proc_args_raw(pid: int) -> bytes | None:
    """Return the raw ``KERN_PROCARGS2`` blob for a pid, or ``None``."""
    libc = _load_libc()
    if libc is None:
        return None
    mib = (ctypes.c_int * 3)(CTL_KERN, KERN_PROCARGS2, pid)
    size = ctypes.c_size_t(0)
    try:
        if libc.sysctl(mib, 3, None, ctypes.byref(size), None, 0) != 0:
            return None
        if size.value <= 0 or size.value > (1 << 22):
            return None
        data = ctypes.create_string_buffer(size.value)
        if libc.sysctl(mib, 3, data, ctypes.byref(size), None, 0) != 0:
            return None
    except (AttributeError, OSError):
        return None
    return data.raw[: size.value]


def parse_proctargs(raw: bytes) -> list[str]:
    """Parse a ``KERN_PROCARGS2`` blob into its argument vector.

    The blob holds the argc, then the executable path, then NUL padding, then
    the NUL-terminated arguments.
    """
    if len(raw) < 4:
        return []
    argc = int.from_bytes(raw[:4], "little")
    if argc <= 0 or argc > 4096:
        return []
    try:
        end = raw.index(b"\x00", 4)
    except ValueError:
        return []
    offset = end + 1
    while offset < len(raw) and raw[offset] == 0:
        offset += 1
    args: list[str] = []
    for _ in range(argc):
        try:
            stop = raw.index(b"\x00", offset)
        except ValueError:
            return []
        args.append(raw[offset:stop].decode("utf-8", "replace"))
        offset = stop + 1
    return args


def _process_argv(pid: int) -> list[str]:
    """Return the argument vector of a pid."""
    raw = _proc_args_raw(pid)
    if raw is not None:
        args = parse_proctargs(raw)
        if args:
            return args
    output = _run_ps(["-p", str(pid), "-o", "command="])
    return output.split()


def is_server_argv(argv: Sequence[str]) -> bool:
    """True when the argument vector starts an ``mlx_lm.server`` process."""
    for arg in argv:
        base = os.path.basename(arg)
        if base == "mlx_lm.server":
            return True
        if base == "server.py" and "mlx_lm" in arg.replace(os.sep, "/").split("/"):
            return True
    return False


def model_from_argv(argv: Sequence[str]) -> str:
    """Extract the ``--model`` path from an argument vector."""
    for index, arg in enumerate(argv):
        if arg == "--model" and index + 1 < len(argv):
            return argv[index + 1]
        if arg.startswith("--model="):
            return arg[len("--model=") :]
    return ""


def collect_servers() -> list[ServerInfo]:
    """Return every running ``mlx_lm.server`` process with its footprint."""
    servers: list[ServerInfo] = []
    own_pid = os.getpid()
    for pid in _list_pids():
        if pid == own_pid:
            continue
        argv = _process_argv(pid)
        if not argv or not is_server_argv(argv):
            continue
        footprint = physical_footprint_bytes(pid)
        if footprint is None:
            continue
        servers.append(
            ServerInfo(pid=pid, model=model_from_argv(argv), footprint_bytes=footprint)
        )
    return sorted(servers, key=lambda server: server.pid)


def _shard_files(model_dir: Path) -> list[Path]:
    """Return the safetensors shard files backing a model directory."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            message = f"unreadable safetensors index {index_path}: {exc}"
            raise GuardError(message) from exc
        weight_map = index.get("weight_map") or {}
        names = sorted({Path(str(value)).name for value in weight_map.values()})
        shards = [model_dir / name for name in names]
        missing = [shard for shard in shards if not shard.is_file()]
        if missing:
            raise GuardError(f"missing safetensors shard: {missing[0]}")
        return shards
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise GuardError(f"no safetensors files found under {model_dir}")
    return shards


def read_safetensors_header(shard: Path) -> dict[str, Any]:
    """Read the JSON header of a safetensors file."""
    try:
        with shard.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) < 8:
                raise GuardError(f"truncated safetensors header in {shard}")
            (header_len,) = struct.unpack("<Q", prefix)
            if header_len <= 0 or header_len > (1 << 26):
                raise GuardError(f"implausible safetensors header length in {shard}")
            blob = handle.read(header_len)
            if len(blob) < header_len:
                raise GuardError(f"truncated safetensors header in {shard}")
    except OSError as exc:
        raise GuardError(f"unreadable safetensors file {shard}: {exc}") from exc
    try:
        header = json.loads(blob)
    except ValueError as exc:
        raise GuardError(f"malformed safetensors header in {shard}: {exc}") from exc
    if not isinstance(header, dict):
        raise GuardError(f"malformed safetensors header in {shard}")
    return header


def ple_backend_enabled(model_dir: Path) -> bool:
    """True when ``config.json`` sets ``text_config.ple_backend``."""
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        return False
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict):
        return False
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        return False
    return bool(text_config.get("ple_backend"))


def estimate_model(model_path: str) -> ModelEstimate:
    """Estimate the resident footprint of a candidate model directory."""
    model_dir = Path(model_path).expanduser()
    if not model_dir.is_dir():
        raise GuardError(f"model path is not a directory: {model_path}")

    tensor_bytes = 0
    ple_bytes = 0
    for shard in _shard_files(model_dir):
        for name, meta in read_safetensors_header(shard).items():
            if name == "__metadata__":
                continue
            offsets = meta.get("data_offsets") or []
            if len(offsets) != 2:
                continue
            size = int(offsets[1]) - int(offsets[0])
            if size <= 0:
                continue
            tensor_bytes += size
            if PLE_TENSOR_MARKER in name:
                ple_bytes += size

    if not ple_backend_enabled(model_dir):
        ple_bytes = 0

    return ModelEstimate(
        model_path=str(model_dir),
        tensor_bytes=tensor_bytes,
        ple_bytes=ple_bytes,
        overhead_bytes=int(OVERHEAD_MARGIN_GB * GB),
    )


def resolve_budget_bytes(budget_gb: float | None, fraction: float) -> int:
    """Return the budget in bytes from an explicit value or a fraction of RAM."""
    if budget_gb is not None:
        return int(budget_gb * GB)
    return int(read_total_memory_bytes() * fraction)


def duplicate_model_paths(servers: Sequence[ServerInfo]) -> list[tuple[str, list[int]]]:
    """Return model paths served by more than one process."""
    by_path: dict[str, list[int]] = {}
    for server in servers:
        if not server.model:
            continue
        by_path.setdefault(normalize_path(server.model), []).append(server.pid)
    return [(path, pids) for path, pids in by_path.items() if len(pids) > 1]


def _print_server_table(
    servers: Sequence[ServerInfo], include_total: bool = True
) -> None:
    """Print the pid, model and footprint table plus the running total."""
    model_width = max([len("model")] + [len(server.model) for server in servers])
    print(f"{'pid':<8} {'model':<{model_width}} {'footprint':>12}")
    for server in servers:
        footprint = format_bytes(server.footprint_bytes)
        print(f"{server.pid:<8} {server.model:<{model_width}} {footprint:>12}")
    if include_total:
        total = format_bytes(sum(server.footprint_bytes for server in servers))
        print(f"{'total':<8} {'':<{model_width}} {total:>12}")


def run_audit(budget_bytes: int) -> int:
    """Audit running servers against the budget."""
    servers = collect_servers()
    print("mlx-memory-guard audit")
    _print_server_table(servers)
    total = sum(server.footprint_bytes for server in servers)
    print(f"budget {format_bytes(budget_bytes)}")

    reasons: list[str] = []
    if total > budget_bytes:
        reasons.append(
            f"running footprint {format_bytes(total)} "
            f"exceeds budget {format_bytes(budget_bytes)}"
        )
    for path, pids in duplicate_model_paths(servers):
        reasons.append(f"model {path} is served by multiple pids {pids}")

    if reasons:
        for reason in reasons:
            print(f"REFUSED: {reason}", file=sys.stderr)
        return 1
    return 0


def run_preflight(model_path: str, budget_bytes: int) -> int:
    """Check a candidate model against the budget and the running servers."""
    servers = collect_servers()
    running_total = sum(server.footprint_bytes for server in servers)

    print("mlx-memory-guard preflight")
    _print_server_table(servers, include_total=False)
    print(f"running total {format_bytes(running_total)}")

    estimate = estimate_model(model_path)
    print(f"candidate     {estimate.model_path}")
    print(f"  tensor bytes {format_bytes(estimate.tensor_bytes)}")
    print(f"  ple bytes    {format_bytes(estimate.ple_bytes)}")
    print(f"  overhead     {format_bytes(estimate.overhead_bytes)}")
    print(f"  estimate     {format_bytes(estimate.resident_bytes)}")

    projected = running_total + estimate.resident_bytes
    print(f"projected     {format_bytes(projected)}")
    print(f"budget        {format_bytes(budget_bytes)}")

    reasons: list[str] = []
    candidate = normalize_path(estimate.model_path)
    for server in servers:
        if server.model and normalize_path(server.model) == candidate:
            reasons.append(
                f"model {estimate.model_path} is already served by pid {server.pid}"
            )
    if projected > budget_bytes:
        reasons.append(
            f"projected footprint {format_bytes(projected)} "
            f"exceeds budget {format_bytes(budget_bytes)}"
        )

    if reasons:
        for reason in reasons:
            print(f"REFUSED: {reason}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(
        prog="mlx-memory-guard",
        description="Refuse to start an MLX model server that would not fit in memory.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--audit", action="store_true", help="report running mlx_lm.server processes"
    )
    modes.add_argument(
        "--preflight",
        action="store_true",
        help="check a candidate model against the budget",
    )
    modes.add_argument(
        "--exec",
        dest="exec_mode",
        action="store_true",
        help="run the preflight then exec a command",
    )
    parser.add_argument("--model", help="candidate model directory for --preflight")
    parser.add_argument(
        "--budget-gb", type=float, default=None, help="explicit budget in GiB"
    )
    parser.add_argument(
        "--budget-fraction",
        type=float,
        default=DEFAULT_BUDGET_FRACTION,
        help="fraction of hw.memsize used when --budget-gb is absent (default 0.75)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the guard and return its exit code."""
    raw = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if "--" in raw:
        index = raw.index("--")
        command = raw[index + 1 :]
        raw = raw[:index]

    parser = build_parser()
    args = parser.parse_args(raw)

    if not (args.audit or args.preflight or args.exec_mode):
        parser.print_usage(sys.stderr)
        print(
            "REFUSED: one of --audit, --preflight or --exec is required",
            file=sys.stderr,
        )
        return 2
    if args.budget_fraction <= 0:
        print("REFUSED: --budget-fraction must be positive", file=sys.stderr)
        return 2

    budget_bytes = resolve_budget_bytes(args.budget_gb, args.budget_fraction)

    try:
        if args.audit:
            return run_audit(budget_bytes)
        if args.preflight:
            if not args.model:
                print("REFUSED: --preflight requires --model PATH", file=sys.stderr)
                return 2
            return run_preflight(args.model, budget_bytes)
        if not command:
            print("REFUSED: --exec requires a command after --", file=sys.stderr)
            return 2
        if not args.model:
            print("REFUSED: --exec requires --model PATH", file=sys.stderr)
            return 2
        code = run_preflight(args.model, budget_bytes)
        if code != 0:
            print("REFUSED: command not executed", file=sys.stderr)
            # A refusal is a successful guard outcome for launchd: exit 0 so a
            # KeepAlive job does not restart-loop while the memory is still
            # committed. A real crash still exits non-zero and is restarted.
            return 0
        try:
            os.execv(command[0], command)
        except OSError as exc:
            print(f"REFUSED: cannot execute {command[0]}: {exc}", file=sys.stderr)
            return 1
        return 0
    except GuardError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
