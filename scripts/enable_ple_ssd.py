#!/usr/bin/env python3
"""Enable BF16 PLE SSD streaming on an MLX artifact by writing its config.

The Qwen4-Exp PLE n-gram table is a 128-shard, BF16, on-disk hash table whose
rows are read on demand instead of being resident.  The MLX-LM loader reads the
``text_config.ple_backend`` block to pick between two modes:

* without the block the loader builds 128 resident ``nn.Embedding`` tables, so
  the whole PLE plane is copied into Metal memory;
* with the block the loader builds an ``ExternalPleTable`` over the original
  shard files, and the ``sanitize`` pass drops every
  ``.ngram_embedding.shards.`` tensor, so the PLE plane stays on the SSD and
  only the requested rows are read.

The second mode does not need a pruned copy of the artifact.  The loader
sanitizes the weight names before it materialises anything, so one artifact
directory can hold the resident backbone and the streamed PLE plane at the same
time.  This tool therefore edits ``config.json`` and nothing else: it never
rewrites, moves, links, or prunes a safetensors file.

The block is verified against the checkpoint before anything is written, because
the loader refuses to start when the block and the artifact disagree:

* ``n_shards`` must equal the number of PLE tensors in the shard index;
* every PLE tensor must carry the same shape, and ``values_per_row`` times the
  n-gram head count must equal ``ple_embed_dim``;
* ``rows_per_shard`` must equal the row count the model derives from the
  n-gram vocabulary geometry.

Usage:
    python scripts/enable_ple_ssd.py ARTIFACT_DIR [options]

The default block is the FlashNext-proven one: ``n_shards`` 128,
``rows_per_shard`` 1250028, ``max_inflight`` 32, ``cache_rows`` 16384,
``hash_backend`` auto, ``read_backend`` mmap, ``long_context_cache_rows`` 32768,
and ``long_context_threshold`` 2048.  The shard count and row count are not
options: they are read from the artifact and verified against it.

The exit status is 0 on success and 2 when the geometry check or the config
write refuses to proceed.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

#: Key under ``text_config`` that the MLX-LM loader reads.
BACKEND_KEY = "ple_backend"

#: Suffix of the backup written next to ``config.json``.
BACKUP_SUFFIX = ".pre-ple-ssd"

#: Marker inside a weight key that identifies a PLE n-gram shard tensor.
PLE_KEY_MARKER = ".ngram_embedding.shards."

#: FlashNext-proven defaults, measured on the Qwen3.8-Flash-Next campaign.
DEFAULT_MAX_INFLIGHT = 32
DEFAULT_CACHE_ROWS = 16384
DEFAULT_LONG_CONTEXT_CACHE_ROWS = 32768
DEFAULT_LONG_CONTEXT_THRESHOLD = 2048
DEFAULT_READ_BACKEND = "mmap"
DEFAULT_HASH_BACKEND = "auto"

READ_BACKENDS = ("pread", "mmap")
HASH_BACKENDS = ("auto", "host", "mlx")


class GeometryError(RuntimeError):
    """Raised when the artifact does not match the PLE geometry the loader needs."""


@dataclass(frozen=True)
class PleGeometry:
    """The PLE geometry read from the artifact's shard index and headers."""

    root: Path
    n_shards: int
    rows_per_shard: int
    values_per_row: int
    ple_embed_dim: int
    ngram_heads: int
    shard_files: tuple[str, ...]

    def as_receipt(self) -> dict:
        """Return the geometry as a JSON-ready mapping."""
        return {
            "n_shards": self.n_shards,
            "rows_per_shard": self.rows_per_shard,
            "values_per_row": self.values_per_row,
            "ple_embed_dim": self.ple_embed_dim,
            "ngram_heads": self.ngram_heads,
            "shard_file_count": len(self.shard_files),
            "shard_files": list(self.shard_files),
        }


def read_safetensors_header(path: Path) -> dict:
    """Return the JSON header of a safetensors file without reading its payload."""
    with path.open("rb") as source:
        raw_length = source.read(8)
        if len(raw_length) != 8:
            raise GeometryError(f"invalid safetensors header: {path}")
        header_length = struct.unpack("<Q", raw_length)[0]
        raw_header = source.read(header_length)
        if len(raw_header) != header_length:
            raise GeometryError(f"short safetensors header: {path}")
    try:
        header = json.loads(raw_header)
    except json.JSONDecodeError as error:
        raise GeometryError(
            f"unreadable safetensors header: {path}: {error}"
        ) from error
    if not isinstance(header, dict):
        raise GeometryError(f"safetensors header is not an object: {path}")
    return header


def is_prime(value: int) -> bool:
    """Return True when the value is a prime number."""
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


def nth_prime_after(start: int, count: int) -> int:
    """Return the count-th prime strictly greater than start."""
    prime = start
    for _ in range(count):
        prime += 1
        while not is_prime(prime):
            prime += 1
    return prime


def ngram_head_count(text_config: dict) -> int:
    """Return the number of n-gram heads the model derives from the config."""
    ngram_size = _positive_int(text_config, "ngram_size")
    heads_per_ngram = _positive_int(text_config, "heads_per_ngram")
    return (ngram_size - 1) * heads_per_ngram


def expected_rows_per_shard(text_config: dict, ple_layer_index: int) -> int:
    """Return the row count the loader derives for one PLE layer.

    This mirrors the model's own n-gram geometry: every n-gram head owns a
    prime-sized slice of the hash vocabulary, the slices are padded to a
    multiple of the vocabulary divisor, and the padded total is split evenly
    over the shards.
    """
    ngram_heads = ngram_head_count(text_config)
    base = _positive_int(text_config, "ngram_vocab_size_base")
    divisor = _positive_int(text_config, "make_ngram_vocab_size_divisible_by")
    n_shards = _positive_int(text_config, "split_ngram_parts")
    sizes = [
        nth_prime_after(base - 1, ple_layer_index * ngram_heads + head + 1)
        for head in range(ngram_heads)
    ]
    padded = math.ceil(sum(sizes) / divisor) * divisor
    return math.ceil(padded / n_shards)


def _positive_int(mapping: dict, key: str) -> int:
    """Return an integer config value that must be present and positive."""
    value = mapping.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise GeometryError(f"text_config.{key} is missing or not a positive integer")
    return value


def ple_shard_keys(weight_map: dict) -> dict:
    """Return the PLE shard index to weight key mapping of a shard index."""
    shard_keys: dict[int, str] = {}
    for key in weight_map:
        if PLE_KEY_MARKER not in key or ".shards." not in key:
            continue
        suffix = key.rsplit(".shards.", 1)[1]
        try:
            shard = int(suffix.split(".weight", 1)[0])
        except ValueError as error:
            raise GeometryError(
                f"unreadable PLE shard number in key {key!r}"
            ) from error
        shard_keys[shard] = key
    return shard_keys


def inspect_geometry(root: Path, text_config: dict) -> PleGeometry:
    """Verify the PLE geometry of an artifact and return it.

    The root is the directory the loader will read the PLE shards from.  It
    must keep the shard index and the shard files themselves, which is why the
    root of a pruned runtime directory cannot serve this role.
    """
    n_shards = _positive_int(text_config, "split_ngram_parts")
    ple_embed_dim = _positive_int(text_config, "ple_embed_dim")
    ngram_heads = ngram_head_count(text_config)
    if ngram_heads <= 0:
        raise GeometryError("text_config gives no n-gram heads")

    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise GeometryError(f"missing shard index: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise GeometryError(f"{index_path} has no weight_map object")

    shard_keys = ple_shard_keys(weight_map)
    if len(shard_keys) != n_shards:
        raise GeometryError(
            f"shard index lists {len(shard_keys)} PLE shards, "
            f"text_config.split_ngram_parts says {n_shards}"
        )
    missing = [shard for shard in range(n_shards) if shard not in shard_keys]
    if missing:
        raise GeometryError(f"missing PLE shards {missing[:8]}")

    headers: dict[str, dict] = {}
    shard_files: set[str] = set()
    rows_per_shard = 0
    values_per_row = 0
    for shard in range(n_shards):
        key = shard_keys[shard]
        filename = weight_map[key]
        if filename not in headers:
            path = root / filename
            if not path.is_file():
                raise GeometryError(f"missing PLE shard file: {path}")
            headers[filename] = read_safetensors_header(path)
        entry = headers[filename].get(key)
        if entry is None:
            raise GeometryError(f"{root / filename} does not hold PLE tensor {key!r}")
        shape = entry.get("shape")
        if not isinstance(shape, list) or len(shape) != 2:
            raise GeometryError(f"unexpected PLE tensor shape for {key!r}: {shape!r}")
        if entry.get("dtype") != "BF16":
            raise GeometryError(
                f"{key!r} is {entry.get('dtype')!r}, the PLE plane must be BF16"
            )
        rows = int(shape[0])
        values = int(shape[1])
        if rows_per_shard == 0:
            rows_per_shard, values_per_row = rows, values
        elif (rows, values) != (rows_per_shard, values_per_row):
            raise GeometryError(
                f"PLE shards have inconsistent shapes: {key!r} is "
                f"{rows}x{values}, expected {rows_per_shard}x{values_per_row}"
            )
        shard_files.add(filename)

    if values_per_row * ngram_heads != ple_embed_dim:
        raise GeometryError(
            f"PLE row width {values_per_row} x {ngram_heads} n-gram heads does "
            f"not match ple_embed_dim {ple_embed_dim}"
        )

    ple_layer_ids = text_config.get("ple_layer_ids")
    if not isinstance(ple_layer_ids, list) or not ple_layer_ids:
        raise GeometryError("text_config.ple_layer_ids is missing or empty")
    for layer_index, layer_id in enumerate(ple_layer_ids):
        expected = expected_rows_per_shard(text_config, layer_index)
        if expected != rows_per_shard:
            raise GeometryError(
                f"PLE layer {layer_id} expects {expected} rows per shard, the "
                f"artifact stores {rows_per_shard}"
            )

    return PleGeometry(
        root=root,
        n_shards=n_shards,
        rows_per_shard=rows_per_shard,
        values_per_row=values_per_row,
        ple_embed_dim=ple_embed_dim,
        ngram_heads=ngram_heads,
        shard_files=tuple(sorted(shard_files)),
    )


def build_backend(geometry: PleGeometry, options: argparse.Namespace) -> dict:
    """Return the ple_backend block for the given geometry and options."""
    return {
        "root": str(geometry.root),
        "n_shards": geometry.n_shards,
        "rows_per_shard": geometry.rows_per_shard,
        "max_inflight": options.max_inflight,
        "cache_rows": options.cache_rows,
        "hash_backend": options.hash_backend,
        "read_backend": options.read_backend,
        "long_context_cache_rows": options.long_context_cache_rows,
        "long_context_threshold": options.long_context_threshold,
    }


def render_config(config: dict) -> bytes:
    """Return the config bytes the loader expects.

    The key order is preserved and the block is appended to ``text_config``,
    which is how the live FlashNext-proven config was written.  Re-running the
    tool on an artifact that already carries the block reproduces the same
    bytes.
    """
    return json.dumps(config, indent=2).encode("utf-8")


def enable(
    artifact: Path,
    root: Path,
    options: argparse.Namespace,
    dry_run: bool = False,
    backup: bool = True,
) -> dict:
    """Write the ple_backend block into the artifact config and report what happened."""
    config_path = artifact / "config.json"
    if not config_path.is_file():
        raise GeometryError(f"missing config: {config_path}")
    raw = config_path.read_bytes()
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as error:
        raise GeometryError(f"unreadable config: {config_path}: {error}") from error
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        raise GeometryError(f"{config_path} has no text_config object")

    geometry = inspect_geometry(root, text_config)
    block = build_backend(geometry, options)

    new_config = dict(config)
    new_text_config = dict(text_config)
    previous = new_text_config.get(BACKEND_KEY)
    new_text_config[BACKEND_KEY] = block
    new_config["text_config"] = new_text_config
    rendered = render_config(new_config)

    backup_path = config_path.with_name(config_path.name + BACKUP_SUFFIX)
    receipt = {
        "artifact": str(artifact),
        "root": str(root),
        "config_path": str(config_path),
        "backup_path": str(backup_path),
        "dry_run": bool(dry_run),
        "written": False,
        "backup_written": False,
        "config_changed": rendered != raw,
        "geometry": geometry.as_receipt(),
        "ple_backend": block,
    }
    if previous is not None:
        receipt["previous_ple_backend"] = previous

    if dry_run:
        return receipt

    if backup and not backup_path.exists():
        backup_path.write_bytes(raw)
        receipt["backup_written"] = True
    config_path.write_bytes(rendered)
    receipt["written"] = True
    return receipt


def build_parser() -> argparse.ArgumentParser:
    """Return the command line parser."""
    parser = argparse.ArgumentParser(
        prog="enable_ple_ssd",
        description=(
            "Write the BF16 PLE SSD streaming block into an MLX artifact "
            "config.json. Only config.json is edited; no safetensors file is "
            "readied, rewritten, moved, or pruned."
        ),
    )
    parser.add_argument(
        "artifact",
        type=Path,
        help="artifact directory holding config.json and the shard index",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help=(
            "directory the loader reads the PLE shards from; defaults to the "
            "artifact directory itself"
        ),
    )
    parser.add_argument(
        "--read-backend",
        choices=READ_BACKENDS,
        default=DEFAULT_READ_BACKEND,
        help="row reader used by the external PLE table (default: mmap)",
    )
    parser.add_argument(
        "--hash-backend",
        choices=HASH_BACKENDS,
        default=DEFAULT_HASH_BACKEND,
        help="n-gram hash backend (default: auto)",
    )
    parser.add_argument(
        "--cache-rows",
        type=int,
        default=DEFAULT_CACHE_ROWS,
        help="resident PLE row cache (default: 16384)",
    )
    parser.add_argument(
        "--max-inflight",
        type=int,
        default=DEFAULT_MAX_INFLIGHT,
        help="admission depth for in-flight shard reads (default: 32)",
    )
    parser.add_argument(
        "--long-context-cache-rows",
        type=int,
        default=DEFAULT_LONG_CONTEXT_CACHE_ROWS,
        help="PLE row cache used above the long-context threshold (default: 32768)",
    )
    parser.add_argument(
        "--long-context-threshold",
        type=int,
        default=DEFAULT_LONG_CONTEXT_THRESHOLD,
        help="token count that switches to the long-context cache (default: 2048)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the block that would be written and change nothing",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help=f"do not write {BACKUP_SUFFIX} next to config.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the tool and return its exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cache_rows < 0 or args.max_inflight < 1:
        parser.error(
            "--cache-rows must not be negative and --max-inflight must be "
            "positive"
        )
    if args.long_context_cache_rows < 0 or args.long_context_threshold < 0:
        parser.error("the long-context options must not be negative")

    artifact = args.artifact.expanduser().resolve()
    root = args.root.expanduser().resolve() if args.root else artifact
    if not artifact.is_dir():
        print(f"enable_ple_ssd: not a directory: {artifact}", file=sys.stderr)
        return 2
    if not root.is_dir():
        print(f"enable_ple_ssd: not a directory: {root}", file=sys.stderr)
        return 2

    try:
        receipt = enable(
            artifact,
            root,
            args,
            dry_run=args.dry_run,
            backup=not args.no_backup,
        )
    except GeometryError as error:
        print(f"enable_ple_ssd: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"enable_ple_ssd: {error}", file=sys.stderr)
        return 2

    print(json.dumps(receipt, indent=2))
    if receipt["written"]:
        print(
            f"enable_ple_ssd: wrote {receipt['config_path']}", file=sys.stderr
        )
    else:
        print("enable_ple_ssd: dry run, nothing written", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
