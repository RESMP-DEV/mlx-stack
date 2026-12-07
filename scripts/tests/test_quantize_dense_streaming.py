"""Tests for the shard-by-shard dense MXFP4 quantizer.

The synthetic-shard tests are hermetic. The artifact test is skipped when the
Qwen4-35B MXFP4 artifact is not present on this machine.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantize_dense_streaming import (  # noqa: E402
    AFFINE8_GROUP_SIZE,
    E2M1_LEVELS,
    MXFP4_BITS,
    MXFP4_GROUP_SIZE,
    dequantize_affine8,
    dequantize_mxfp4,
    e2m1_encode,
    e8m0_decode,
    e8m0_encode_round_up,
    pack_codes,
    pack_nibbles,
    quantize_affine8,
    quantize_mxfp4,
    quantization_config,
    quantize_shard,
    read_header,
    run_artifact,
    unpack_nibbles,
    write_safetensors,
)

ARTIFACT_DIR = Path("/Users/kearm/models/Qwen4-35B-A3B-MLX-GPTQ-MXFP4")

DENSE_WEIGHT = "model.layers.0.linear_attn.in_proj_qkv.weight"
NORM_WEIGHT = "model.layers.0.linear_attn.norm.weight"
RAW_PARAM = "model.layers.0.linear_attn.A_log"
EXPERT_WEIGHT = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
EXPERT_SCALES = "model.layers.0.mlp.switch_mlp.gate_proj.scales"
INT_TENSOR = "model.layers.1.ple.ple_embedding.ngram_heads_offsets"


def _bf16(values: np.ndarray) -> bytes:
    """Encode float32 as bfloat16 bytes (top 16 bits of float32)."""
    wide = values.astype(np.float32).view(np.uint32)
    return (wide >> np.uint32(16)).astype(np.uint16).tobytes()


def _make_synthetic_shard(path: Path) -> dict[str, bytes]:
    rng = np.random.default_rng(20261204)
    dense = rng.standard_normal((64, 128)).astype(np.float32)
    norm = rng.standard_normal((16,)).astype(np.float32)
    raw = rng.standard_normal((4,)).astype(np.float32)
    expert = np.arange(64, dtype=np.uint32).reshape(1, 4, 16)
    expert_scales = np.full((1, 4, 2), 127, dtype=np.uint8)
    offsets = np.arange(3, dtype=np.int64)
    payloads = {
        DENSE_WEIGHT: _bf16(dense),
        NORM_WEIGHT: _bf16(norm),
        RAW_PARAM: _bf16(raw),
        EXPERT_WEIGHT: expert.tobytes(),
        EXPERT_SCALES: expert_scales.tobytes(),
        INT_TENSOR: offsets.tobytes(),
    }
    tensors = [
        (DENSE_WEIGHT, "BF16", (64, 128), payloads[DENSE_WEIGHT]),
        (NORM_WEIGHT, "BF16", (16,), payloads[NORM_WEIGHT]),
        (RAW_PARAM, "BF16", (4,), payloads[RAW_PARAM]),
        (EXPERT_WEIGHT, "U32", (1, 4, 16), payloads[EXPERT_WEIGHT]),
        (EXPERT_SCALES, "U8", (1, 4, 2), payloads[EXPERT_SCALES]),
        (INT_TENSOR, "I64", (3,), payloads[INT_TENSOR]),
    ]
    write_safetensors(path, tensors, metadata={"format": "test"})
    return payloads


def _decode_bf16(payload: bytes, shape: tuple[int, int]) -> np.ndarray:
    words = np.frombuffer(payload, dtype=np.uint16).astype(np.uint32)
    return (words << np.uint32(16)).view(np.float32).reshape(shape)


def test_e2m1_ties_round_to_even():
    """MLX rounds E2M1 ties to the even neighbour."""
    # MLX's thresholds (mlx/backend/metal/kernels/fp4.h:7-32) round each tie to
    # the even neighbour of the E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
    values = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
    codes = e2m1_encode(values)
    assert codes.tolist() == [0, 2, 2, 4, 4, 6, 6]
    assert E2M1_LEVELS[(codes & 0x7).astype(np.int64)].tolist() == [
        0.0,
        1.0,
        1.0,
        2.0,
        2.0,
        4.0,
        4.0,
    ]


def test_e2m1_saturates_at_six():
    codes = e2m1_encode(np.array([5.5, 100.0, -100.0], dtype=np.float32))
    assert codes.tolist() == [0x7, 0x7, 0xF]


def test_e8m0_round_up_is_the_smallest_power_of_two_above_the_request():
    requests = np.array([0.0, 0.1, 0.5, 1.0, 1.0001, 3.0, 6.0, 12.0], dtype=np.float32)
    codes = e8m0_encode_round_up(requests)
    decoded = e8m0_decode(codes)
    assert decoded[0] == np.float32(2.0)  # MLX decodes code 0 as 2.0
    for request, value in zip(requests[1:], decoded[1:]):
        assert value >= request
        assert value < request * np.float32(2.0)


def test_pack_nibbles_puts_the_first_code_in_the_low_nibble():
    codes = np.arange(8, dtype=np.uint8)
    words = pack_nibbles(codes)
    assert words.shape == (1,)
    assert int(words[0]) == 0x76543210
    assert unpack_nibbles(words, 8).tolist() == codes.tolist()


def test_quantize_mxfp4_shapes_and_reconstruction():
    rng = np.random.default_rng(7)
    weight = rng.standard_normal((8, 64)).astype(np.float32)
    packed, scales = quantize_mxfp4(weight, group_size=32)
    assert packed.shape == (8, 8)
    assert packed.dtype == np.uint32
    assert scales.shape == (8, 2)
    assert scales.dtype == np.uint8
    restored = dequantize_mxfp4(packed, scales, group_size=32)
    assert restored.shape == weight.shape
    # Every restored value lies on the E2M1 grid scaled by the block scale.
    scale = e8m0_decode(scales)
    blocks = np.abs(restored).reshape(8, 2, 32)
    relative = blocks / scale[:, :, None]
    assert set(np.unique(np.round(relative, 5)).tolist()) <= set(
        np.round(E2M1_LEVELS, 5).tolist()
    )
    # The block maximum never saturates below 6.0.
    assert np.all(blocks.max(axis=-1) >= 3.0 * scale)


def test_quantize_shard_keeps_untouched_tensors_byte_identical(tmp_path):
    source = tmp_path / "model-00001.safetensors"
    destination = tmp_path / "out" / "model-00001.safetensors"
    payloads = _make_synthetic_shard(source)
    report = quantize_shard(source, destination, MXFP4_GROUP_SIZE, "mxfp4")
    assert report["quantized_tensors"] == 1
    assert report["kept_tensors"] == 5

    header, data_start = read_header(destination)
    assert DENSE_WEIGHT in header
    assert "model.layers.0.linear_attn.in_proj_qkv.scales" in header
    assert header[DENSE_WEIGHT]["dtype"] == "U32"
    assert header[DENSE_WEIGHT]["shape"] == [64, 16]
    assert header["model.layers.0.linear_attn.in_proj_qkv.scales"]["dtype"] == "U8"
    assert header["model.layers.0.linear_attn.in_proj_qkv.scales"]["shape"] == [64, 4]

    with destination.open("rb") as handle:
        handle.seek(data_start)
        blob = handle.read()
    for name, dtype, shape in (
        (NORM_WEIGHT, "BF16", (16,)),
        (RAW_PARAM, "BF16", (4,)),
        (EXPERT_WEIGHT, "U32", (1, 4, 16)),
        (EXPERT_SCALES, "U8", (1, 4, 2)),
        (INT_TENSOR, "I64", (3,)),
    ):
        start, end = header[name]["data_offsets"]
        assert blob[start:end] == payloads[name], name


def test_quantize_shard_output_is_readable_by_safetensors(tmp_path):
    from safetensors import safe_open

    source = tmp_path / "model-00001.safetensors"
    destination = tmp_path / "out" / "model-00001.safetensors"
    _make_synthetic_shard(source)
    quantize_shard(source, destination, MXFP4_GROUP_SIZE, "mxfp4")
    with safe_open(destination, framework="numpy") as handle:
        assert set(handle.keys()) == {
            DENSE_WEIGHT,
            "model.layers.0.linear_attn.in_proj_qkv.scales",
            NORM_WEIGHT,
            RAW_PARAM,
            EXPERT_WEIGHT,
            EXPERT_SCALES,
            INT_TENSOR,
        }
        packed = handle.get_tensor(DENSE_WEIGHT)
        scales = handle.get_tensor("model.layers.0.linear_attn.in_proj_qkv.scales")
    assert packed.shape == (64, 16)
    assert scales.shape == (64, 4)


def test_quantized_values_land_on_the_mlx_grid(tmp_path):
    source = tmp_path / "model-00001.safetensors"
    destination = tmp_path / "out" / "model-00001.safetensors"
    payloads = _make_synthetic_shard(source)
    quantize_shard(source, destination, MXFP4_GROUP_SIZE, "mxfp4")
    header, data_start = read_header(destination)
    with destination.open("rb") as handle:
        handle.seek(data_start)
        blob = handle.read()
    start, end = header[DENSE_WEIGHT]["data_offsets"]
    packed = np.frombuffer(blob[start:end], dtype="<u4").reshape(64, 16)
    start, end = header["model.layers.0.linear_attn.in_proj_qkv.scales"]["data_offsets"]
    scales = np.frombuffer(blob[start:end], dtype=np.uint8).reshape(64, 4)
    restored = dequantize_mxfp4(packed, scales, group_size=32)
    original = np.frombuffer(payloads[DENSE_WEIGHT], dtype=np.uint16).astype(np.uint32)
    original = (original << np.uint32(16)).view(np.float32).reshape(64, 128)
    # The reconstruction error is bounded by the E2M1 grid spacing of the block.
    block_scale = e8m0_decode(scales)[:, :, None]
    assert restored.shape == original.shape
    error = np.abs(restored.reshape(64, 4, 32) - original.reshape(64, 4, 32))
    # The coarsest E2M1 interval is 4 to 6, so half of it bounds the error.
    assert np.all(error <= 1.0 * block_scale)


def test_quantize_affine8_uses_float32_scales_biases_and_round_trips():
    rng = np.random.default_rng(46)
    weight = rng.standard_normal((16, 128)).astype(np.float32) * np.float32(0.05)
    codes, scales, biases = quantize_affine8(weight, group_size=64)
    assert codes.dtype == np.uint8
    assert codes.min() >= 0 and codes.max() <= 255
    assert scales.dtype == np.float32
    assert biases.dtype == np.float32
    assert scales.shape == (16, 2)
    assert biases.shape == (16, 2)
    restored = dequantize_affine8(pack_codes(codes, 8), scales, biases, group_size=64)
    assert restored.dtype == np.float32
    block_error = np.abs(restored - weight).reshape(16, 2, 64).max(axis=-1)
    assert np.all(block_error <= scales + np.float32(1e-12))


def test_quantize_shard_affine8_writes_float32_scales_biases_and_round_trips(
    tmp_path,
):
    source = tmp_path / "model-00001.safetensors"
    destination = tmp_path / "out" / "model-00001.safetensors"
    payloads = _make_synthetic_shard(source)
    report = quantize_shard(source, destination, AFFINE8_GROUP_SIZE, "affine8")
    assert report["quantized_tensors"] == 1
    assert report["kept_tensors"] == 5
    header, data_start = read_header(destination)
    base = "model.layers.0.linear_attn.in_proj_qkv"
    assert header[DENSE_WEIGHT]["dtype"] == "U32"
    assert header[DENSE_WEIGHT]["shape"] == [64, 32]
    assert header[f"{base}.scales"]["dtype"] == "F32"
    assert header[f"{base}.scales"]["shape"] == [64, 2]
    assert header[f"{base}.biases"]["dtype"] == "F32"
    assert header[f"{base}.biases"]["shape"] == [64, 2]
    with destination.open("rb") as handle:
        handle.seek(data_start)
        blob = handle.read()
    packed = np.frombuffer(
        blob[slice(*header[DENSE_WEIGHT]["data_offsets"])], dtype="<u4"
    ).reshape(64, 32)
    scales = np.frombuffer(
        blob[slice(*header[f"{base}.scales"]["data_offsets"])], dtype="<f4"
    ).reshape(64, 2)
    biases = np.frombuffer(
        blob[slice(*header[f"{base}.biases"]["data_offsets"])], dtype="<f4"
    ).reshape(64, 2)
    restored = dequantize_affine8(packed, scales, biases, group_size=64)
    original = _decode_bf16(payloads[DENSE_WEIGHT], (64, 128))
    error = np.abs(restored - original).reshape(64, 2, 64).max(axis=-1)
    assert np.all(error <= scales + np.float32(1e-6))
    # The affine scales/biases are real float32 bytes, not uint16 reinterpreted.
    assert scales.dtype == np.float32 and biases.dtype == np.float32
    assert not np.all(np.isinf(scales)) and not np.all(np.isnan(biases))


def test_affine8_artifact_plan_writes_loader_config(tmp_path):
    source = tmp_path / "model-00001.safetensors"
    _make_synthetic_shard(source)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 64 * 128 * 2},
                "weight_map": {
                    DENSE_WEIGHT: "model-00001.safetensors",
                    NORM_WEIGHT: "model-00001.safetensors",
                },
            },
            indent=4,
        )
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "quantization": {
                    "group_size": 32,
                    "bits": 4,
                    "mode": "mxfp4",
                },
            },
            indent=4,
        )
    )
    output = tmp_path / "quantized"
    summary = run_artifact(tmp_path, output, 64, "affine8", True, None)
    assert summary["mode"] == "affine8"
    assert summary["group_size"] == 64
    assert summary["bits"] == 8
    assert summary["original_bytes"] == 64 * 128 * 2
    assert summary["quantized_bytes"] == 64 * 128 + 64 * 2 * 4
    # Dry run must not write any output files.
    assert not output.exists()
    summary = run_artifact(
        tmp_path, output, AFFINE8_GROUP_SIZE, "affine8", False, None
    )
    index = json.loads((output / "model.safetensors.index.json").read_text())
    base = "model.layers.0.linear_attn.in_proj_qkv"
    assert index["weight_map"][DENSE_WEIGHT] == "model-00001.safetensors"
    assert index["weight_map"][f"{base}.scales"] == "model-00001.safetensors"
    assert index["weight_map"][f"{base}.biases"] == "model-00001.safetensors"
    config = json.loads((output / "config.json").read_text())
    loader_quantization = config["quantization"]
    assert loader_quantization["group_size"] == 32
    assert loader_quantization["bits"] == 4
    assert loader_quantization["mode"] == "mxfp4"
    base = "model.layers.0.linear_attn.in_proj_qkv"
    assert loader_quantization[base] == quantization_config(64, "affine8")
    assert config["quantization_config"] == config["quantization"]


@pytest.mark.skipif(
    not (ARTIFACT_DIR / "model-00001.safetensors").exists(),
    reason="Qwen4-35B MXFP4 artifact is not present on this machine",
)
def test_artifact_expert_tensors_use_the_layout_this_quantizer_emits():
    """The artifact's MXFP4 tensors use the same layout this quantizer writes.

    The artifact stores expert weights as ``{path}.weight`` (U32, last dim
    in_features * bits / 32) plus a sibling ``{path}.scales`` (U8, last dim
    in_features / group_size). The dense quantizer must emit exactly that
    layout so one loader handles both.
    """
    shard = ARTIFACT_DIR / "model-00001.safetensors"
    header, _ = read_header(shard)
    weight = header["model.layers.0.mlp.switch_mlp.gate_proj.weight"]
    scales = header["model.layers.0.mlp.switch_mlp.gate_proj.scales"]
    in_features = 2048  # hidden_size of Qwen4-35B-A3B
    assert weight["dtype"] == "U32"
    assert scales["dtype"] == "U8"
    assert weight["shape"][-1] == in_features * MXFP4_BITS // 32
    assert scales["shape"][-1] == in_features // MXFP4_GROUP_SIZE
    # A dense tensor with the same in_features must pack to the same layout.
    packed, dense_scales = quantize_mxfp4(
        np.zeros((8, in_features), dtype=np.float32), group_size=MXFP4_GROUP_SIZE
    )
    assert packed.shape[-1] == weight["shape"][-1]
    assert dense_scales.shape[-1] == scales["shape"][-1]
