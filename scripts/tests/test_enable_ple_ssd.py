"""Offline tests for the BF16 PLE SSD streaming recipe.

Every test builds a throwaway artifact: a config.json, a shard index, and a
fake safetensors file whose header carries the PLE tensors.  No real model
file and no Metal device are needed, because the tool only reads safetensors
headers.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.enable_ple_ssd as enable_ple_ssd  # noqa: E402

#: The first sixteen primes above 99 are the n-gram head vocabularies of the
#: test artifact.  The model pads their sum up to a multiple of 512 and splits
#: the padded total over four shards, so the artifact holds 640 rows a shard.
HEAD_VOCABULARY_PRIMES = (
    101,
    103,
    107,
    109,
    113,
    127,
    131,
    137,
    139,
    149,
    151,
    157,
    163,
    167,
    173,
    179,
)
PADDED_VOCABULARY = 2560
EXPECTED_ROWS_PER_SHARD = PADDED_VOCABULARY // 4
EXPECTED_VALUES_PER_ROW = 4
EXPECTED_NGRAM_HEADS = 16


def _write_fake_safetensors(path: Path, shapes: dict) -> bytes:
    """Write a small but valid safetensors file and return its bytes."""
    header = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    for key, (rows, values) in shapes.items():
        size = rows * values * 2
        header[key] = {
            "dtype": "BF16",
            "shape": [rows, values],
            "data_offsets": [len(payload), len(payload) + size],
        }
        payload.extend(b"\x00" * size)
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((-len(raw)) % 8)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        handle.write(payload)
    return path.read_bytes()


def _build_artifact(
    tmp_path: Path,
    *,
    rows: int = EXPECTED_ROWS_PER_SHARD,
    values: int = EXPECTED_VALUES_PER_ROW,
    split_ngram_parts: int = 4,
    index_shards: int = 4,
    ple_embed_dim: int = 64,
) -> Path:
    """Build a throwaway artifact directory with a fake PLE plane."""
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    text_config = {
        "heads_per_ngram": 8,
        "make_ngram_vocab_size_divisible_by": 512,
        "ngram_size": 3,
        "ngram_vocab_size_base": 100,
        "ple_embed_dim": ple_embed_dim,
        "ple_layer_ids": [2],
        "split_ngram_parts": split_ngram_parts,
    }
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": text_config,
    }
    (artifact / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    shard_file = "model-00001.safetensors"
    weight_map = {
        f"model.layers.1.ple.ple_embedding.ngram_embedding.shards.{shard}.weight": (
            shard_file
        )
        for shard in range(index_shards)
    }
    index = {"metadata": {"total_size": 1}, "weight_map": weight_map}
    (artifact / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )
    _write_fake_safetensors(
        artifact / shard_file, {key: (rows, values) for key in weight_map}
    )
    return artifact


def _expected_block(artifact: Path, **overrides) -> dict:
    """Return the block the tool must write for the test artifact."""
    block = {
        "root": str(artifact.resolve()),
        "n_shards": 4,
        "rows_per_shard": EXPECTED_ROWS_PER_SHARD,
        "max_inflight": 32,
        "cache_rows": 16384,
        "hash_backend": "auto",
        "read_backend": "mmap",
        "long_context_cache_rows": 32768,
        "long_context_threshold": 2048,
    }
    block.update(overrides)
    return block


def _run(argv: list[str]) -> tuple:
    """Run the tool and return its exit code plus the captured streams."""
    import io
    from contextlib import redirect_stderr, redirect_stdout

    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = enable_ple_ssd.main(argv)
    return code, out.getvalue(), err.getvalue()


def test_dry_run_prints_the_block_and_changes_nothing(tmp_path):
    artifact = _build_artifact(tmp_path)
    config_path = artifact / "config.json"
    shard_path = artifact / "model-00001.safetensors"
    original_config = config_path.read_bytes()
    original_shards = shard_path.read_bytes()

    code, out, err = _run([str(artifact), "--dry-run"])

    assert code == 0
    receipt = json.loads(out)
    assert receipt["ple_backend"] == _expected_block(artifact)
    assert list(receipt["ple_backend"]) == [
        "root",
        "n_shards",
        "rows_per_shard",
        "max_inflight",
        "cache_rows",
        "hash_backend",
        "read_backend",
        "long_context_cache_rows",
        "long_context_threshold",
    ]
    assert receipt["dry_run"] is True
    assert receipt["written"] is False
    assert receipt["backup_written"] is False
    assert receipt["geometry"]["n_shards"] == 4
    assert receipt["geometry"]["rows_per_shard"] == EXPECTED_ROWS_PER_SHARD
    assert receipt["geometry"]["values_per_row"] == EXPECTED_VALUES_PER_ROW
    assert receipt["geometry"]["ple_embed_dim"] == 64
    assert receipt["geometry"]["ngram_heads"] == EXPECTED_NGRAM_HEADS
    assert "dry run" in err

    assert config_path.read_bytes() == original_config
    assert shard_path.read_bytes() == original_shards
    assert not (artifact / "config.json.pre-ple-ssd").exists()


def test_real_run_writes_the_block_and_backs_up_the_config(tmp_path):
    artifact = _build_artifact(tmp_path)
    config_path = artifact / "config.json"
    backup_path = artifact / "config.json.pre-ple-ssd"
    shard_path = artifact / "model-00001.safetensors"
    original_config = config_path.read_bytes()
    original_shards = shard_path.read_bytes()

    code, out, err = _run([str(artifact)])

    assert code == 0
    receipt = json.loads(out)
    assert receipt["written"] is True
    assert receipt["backup_written"] is True
    assert receipt["config_changed"] is True

    assert backup_path.read_bytes() == original_config

    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["text_config"]["ple_backend"] == _expected_block(artifact)
    assert config["text_config"]["split_ngram_parts"] == 4
    assert shard_path.read_bytes() == original_shards
    assert "wrote" in err


def test_no_backup_flag_leaves_the_config_alone_on_disk(tmp_path):
    artifact = _build_artifact(tmp_path)
    config_path = artifact / "config.json"

    code, out, _ = _run([str(artifact), "--no-backup"])

    assert code == 0
    receipt = json.loads(out)
    assert receipt["written"] is True
    assert receipt["backup_written"] is False
    assert not (artifact / "config.json.pre-ple-ssd").exists()
    written = json.loads(config_path.read_text(encoding="utf-8"))
    assert "ple_backend" in written["text_config"]


def test_second_run_keeps_the_original_backup_and_is_idempotent(tmp_path):
    artifact = _build_artifact(tmp_path)
    config_path = artifact / "config.json"
    backup_path = artifact / "config.json.pre-ple-ssd"
    original_config = config_path.read_bytes()

    code, _, _ = _run([str(artifact)])
    assert code == 0
    first_config = config_path.read_bytes()

    code, out, _ = _run([str(artifact)])
    assert code == 0
    receipt = json.loads(out)
    assert receipt["backup_written"] is False
    assert receipt["config_changed"] is False
    assert config_path.read_bytes() == first_config
    assert backup_path.read_bytes() == original_config


def test_options_override_the_flashnext_defaults(tmp_path):
    artifact = _build_artifact(tmp_path)

    code, out, _ = _run(
        [
            str(artifact),
            "--read-backend",
            "pread",
            "--hash-backend",
            "host",
            "--cache-rows",
            "32",
            "--max-inflight",
            "4",
            "--long-context-cache-rows",
            "64",
            "--long-context-threshold",
            "128",
        ]
    )

    assert code == 0
    receipt = json.loads(out)
    assert receipt["ple_backend"] == _expected_block(
        artifact,
        read_backend="pread",
        hash_backend="host",
        cache_rows=32,
        max_inflight=4,
        long_context_cache_rows=64,
        long_context_threshold=128,
    )


def test_row_count_that_disagrees_with_the_config_is_refused(tmp_path):
    artifact = _build_artifact(tmp_path, rows=512)
    config_path = artifact / "config.json"
    original_config = config_path.read_bytes()

    code, out, err = _run([str(artifact)])

    assert code == 2
    assert out == ""
    assert "rows per shard" in err
    assert config_path.read_bytes() == original_config
    assert not (artifact / "config.json.pre-ple-ssd").exists()


def test_row_width_that_disagrees_with_ple_embed_dim_is_refused(tmp_path):
    artifact = _build_artifact(tmp_path, ple_embed_dim=128)
    config_path = artifact / "config.json"
    original_config = config_path.read_bytes()

    code, out, err = _run([str(artifact)])

    assert code == 2
    assert out == ""
    assert "ple_embed_dim" in err
    assert config_path.read_bytes() == original_config


def test_shard_count_that_disagrees_with_the_index_is_refused(tmp_path):
    artifact = _build_artifact(tmp_path, split_ngram_parts=4, index_shards=2)
    config_path = artifact / "config.json"
    original_config = config_path.read_bytes()

    code, out, err = _run([str(artifact)])

    assert code == 2
    assert out == ""
    assert "split_ngram_parts" in err
    assert config_path.read_bytes() == original_config


def test_missing_shard_index_is_refused(tmp_path):
    artifact = _build_artifact(tmp_path)
    (artifact / "model.safetensors.index.json").unlink()
    config_path = artifact / "config.json"
    original_config = config_path.read_bytes()

    code, out, err = _run([str(artifact)])

    assert code == 2
    assert out == ""
    assert "shard index" in err
    assert config_path.read_bytes() == original_config


def test_missing_config_is_refused(tmp_path):
    artifact = _build_artifact(tmp_path)
    (artifact / "config.json").unlink()

    code, out, err = _run([str(artifact)])

    assert code == 2
    assert out == ""
    assert "missing config" in err


def test_artifact_without_a_text_config_is_refused(tmp_path):
    artifact = _build_artifact(tmp_path)
    (artifact / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe"}, indent=2), encoding="utf-8"
    )

    code, out, err = _run([str(artifact)])

    assert code == 2
    assert out == ""
    assert "text_config" in err


def test_read_backend_choice_is_validated(tmp_path):
    artifact = _build_artifact(tmp_path)

    with pytest.raises(SystemExit) as excinfo:
        _run([str(artifact), "--read-backend", "nosuch"])

    assert excinfo.value.code == 2
