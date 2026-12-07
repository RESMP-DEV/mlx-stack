#!/usr/bin/env python3
"""Shard-by-shard MXFP4 quantizer for the dense BF16 bucket of a Qwen4 MoE artifact.

Contract
--------
Reads one ``.safetensors`` shard at a time, quantizes only the dense BF16
linear weights inside it to MXFP4 (group_size 32, bits 4), and writes a
replacement shard plus an updated ``model.safetensors.index.json``. The full
model is never materialized: peak resident bytes are bounded by a single
shard's quantized output, not by the artifact size.

What it replaces
----------------
The blocked path was ``mlx_lm.convert`` over the 106 GB BF16 source, which
loads the whole model and hit a Metal command-buffer timeout on the M4. This
script does the same MXFP4 packing for the dense bucket without that load.

Non-claims
----------
This script does not quantize the MoE expert weights (already MXFP4 in the
artifact), the PLE ngram embedding table (BF16 by design), ``lm_head``
(owned by a separate work order), or any 1-D norm/conv/parameter tensor.
It does not run a quality evaluation; a quantized artifact produced by this
script needs its own acceptance run.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

F4E2M1_MAX = 6.0
MXFP4_GROUP_SIZE = 32
MXFP4_BITS = 4
ELEMENTS_PER_UINT32 = 32 // MXFP4_BITS  # 8 nibbles per uint32 word
AFFINE8_BITS = 8
AFFINE8_GROUP_SIZE = 64

SAFETENSORS_DTYPES = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "U16": "uint16",
    "I16": "int16",
    "F16": "float16",
    "BF16": "bfloat16",
    "I32": "int32",
    "U32": "uint32",
    "F32": "float32",
    "F64": "float64",
    "I64": "int64",
    "U64": "uint64",
}

# E2M1 levels indexed by the 3-bit magnitude code, matching MLX's FP4_LUT
# (mlx/backend/cpu/quantized.cpp:31-47).
E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)

# nn.Linear leaf modules of mlx_lm.models.qwen4_exp, keyed by the trailing
# attribute path of the checkpoint tensor. Everything else in the dense bucket
# is a norm, a conv, or a raw parameter and must stay BF16.
QUANTIZABLE_SUFFIXES = (
    "attn.q_proj.weight",
    "attn.k_proj.weight",
    "attn.v_proj.weight",
    "attn.o_proj.weight",
    "attn.indexer.index_qk_proj.weight",
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.in_proj_a.weight",
    "linear_attn.in_proj_b.weight",
    "linear_attn.out_proj.weight",
    "mlp.gate.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
    "mlp.shared_expert_gate.weight",
    "input_mix_weight_down.weight",
    "input_mix_weight_up.weight",
    "block_inject_weight.weight",
    "ple.key_proj.weight",
    "ple.value_proj.weight",
)

# Never quantized, even though they are dense BF16 tensors.
EXCLUDED_SUFFIXES = (
    "lm_head.weight",
    "embed_tokens.weight",
    "ple_embedding.ngram_embedding.shards",
)


class StreamingQuantError(RuntimeError):
    """Raised when a shard cannot be quantized as requested."""


# ---------------------------------------------------------------- mxfp4 core


def _round_half_away_from_zero(values: np.ndarray) -> np.ndarray:
    """C ``std::round`` semantics (half away from zero), not banker's rounding."""
    return np.trunc(values + np.copysign(0.5, values))


def e8m0_encode_round_up(scales: np.ndarray) -> np.ndarray:
    """Encode non-negative scales as E8M0, rounding up to the next power of two.

    Mirrors MLX ``to_fp8_e8m0_round_up`` (mlx/backend/cpu/quantized.cpp:1067-1075)
    and ``mx_scale_round_up`` (mlx/backend/metal/kernels/fp8.h:85-91): the block
    scale is the smallest E8M0 value that is >= the requested scale, so a block's
    largest elements never saturate.
    """
    values = np.asarray(scales, dtype=np.float32)
    finite = np.isfinite(values)
    positive = np.where(values > 0.0, values, np.float32(1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        exponent = np.log2(positive)
    exponent = _round_half_away_from_zero(exponent)
    exponent = np.clip(exponent, -127.0, 127.0)
    codes = (exponent + 127.0).astype(np.uint8)
    codes = np.where(values > 0.0, codes, np.uint8(0))
    codes = np.where(finite, codes, np.uint8(0xFF))
    decoded = e8m0_decode(codes)
    codes = np.where(
        (codes < 0xFE) & (decoded < values), codes + np.uint8(1), codes
    ).astype(np.uint8)
    return codes


def e8m0_decode(codes: np.ndarray) -> np.ndarray:
    """Decode E8M0 codes to float32 using MLX's float decode path.

    Mirrors ``fp8_e8m0::operator float()`` (mlx/backend/metal/kernels/fp8.h:74-77):
    code 0 decodes to 2.0 and every other code to 2 ** (code - 127).
    """
    values = np.asarray(codes, dtype=np.int32)
    exponents = np.where(values == 0, 1, values - 127)
    return np.exp2(exponents.astype(np.float32))


def e2m1_encode(values: np.ndarray) -> np.ndarray:
    """Encode float32 values as 4-bit E2M1 codes with MLX's rounding.

    Mirrors ``fp4_e2m1`` (mlx/backend/metal/kernels/fp4.h:7-32) and
    ``to_fp4_e2m1`` (mlx/backend/cpu/quantized.cpp:1088-1115): round to
    nearest even on the E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
    """
    values = np.asarray(values, dtype=np.float32)
    magnitude = np.abs(values)
    codes = np.select(
        [
            magnitude > 5.0,
            magnitude >= 3.5,
            magnitude > 2.5,
            magnitude >= 1.75,
            magnitude > 1.25,
            magnitude >= 0.75,
            magnitude > 0.25,
        ],
        [7, 6, 5, 4, 3, 2, 1],
        default=0,
    ).astype(np.uint8)
    signs = (np.signbit(values).astype(np.uint8) << 3).astype(np.uint8)
    codes = (codes | signs).astype(np.uint8)
    return np.where(np.isnan(values), np.uint8(0x7), codes).astype(np.uint8)


def pack_nibbles(codes: np.ndarray) -> np.ndarray:
    """Pack uint8 E2M1 codes into MLX's uint32 word layout.

    8 consecutive codes per uint32 word, first code in the least-significant
    nibble. Matches MLX's affine packer (mlx/backend/cpu/quantized.cpp:1203)
    and the Metal kernel's byte pairing (fp_quantized.h:2246).
    """
    codes = np.asarray(codes, dtype=np.uint8)
    *lead, count = codes.shape
    if count % ELEMENTS_PER_UINT32 != 0:
        raise StreamingQuantError(
            f"last dim {count} is not a multiple of {ELEMENTS_PER_UINT32}"
        )
    grouped = codes.reshape(*lead, count // ELEMENTS_PER_UINT32, ELEMENTS_PER_UINT32)
    words = np.zeros((*lead, count // ELEMENTS_PER_UINT32), dtype=np.uint32)
    for index in range(ELEMENTS_PER_UINT32):
        words |= grouped[..., index].astype(np.uint32) << np.uint32(MXFP4_BITS * index)
    return words


def unpack_nibbles(words: np.ndarray, out_cols: int) -> np.ndarray:
    """Inverse of :func:`pack_nibbles`."""
    words = np.asarray(words, dtype=np.uint32)
    per = ELEMENTS_PER_UINT32
    parts = [
        (words >> np.uint32(MXFP4_BITS * index)) & np.uint32(0xF)
        for index in range(per)
    ]
    codes = np.stack(parts, axis=-1).reshape(*words.shape[:-1], words.shape[-1] * per)
    return codes[..., :out_cols].astype(np.uint8)


def quantize_mxfp4(
    weight: np.ndarray, group_size: int = MXFP4_GROUP_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a float32 weight to MXFP4.

    Returns the packed uint32 weight and the uint8 E8M0 block scales, in the
    layout MLX stores for ``mode="mxfp4"``.
    """
    weight = np.asarray(weight, dtype=np.float32)
    if weight.ndim < 2:
        raise StreamingQuantError(f"mxfp4 needs a 2-D weight, got shape {weight.shape}")
    in_features = weight.shape[-1]
    if in_features % group_size != 0:
        raise StreamingQuantError(
            f"in_features {in_features} is not a multiple of group_size {group_size}"
        )
    *lead, _ = weight.shape
    n_groups = in_features // group_size
    blocks = weight.reshape(*lead, n_groups, group_size)
    amax = np.abs(blocks).max(axis=-1)
    requested = (amax / np.float32(F4E2M1_MAX)).astype(np.float32)
    scale_codes = e8m0_encode_round_up(requested)
    scale = e8m0_decode(scale_codes)[..., None]
    codes = e2m1_encode(blocks / scale).reshape(*lead, in_features)
    return pack_nibbles(codes), scale_codes


def dequantize_mxfp4(
    packed: np.ndarray, scale_codes: np.ndarray, group_size: int = MXFP4_GROUP_SIZE
) -> np.ndarray:
    """Dequantize an MXFP4 weight back to float32."""
    packed = np.asarray(packed, dtype=np.uint32)
    scale_codes = np.asarray(scale_codes, dtype=np.uint8)
    in_features = packed.shape[-1] * ELEMENTS_PER_UINT32
    codes = unpack_nibbles(packed, in_features)
    *lead, _ = codes.shape
    n_groups = in_features // group_size
    values = E2M1_LEVELS[codes & np.uint8(0x7)] * np.where(
        (codes & np.uint8(0x8)) != 0, np.float32(-1.0), np.float32(1.0)
    )
    values = values.reshape(*lead, n_groups, group_size)
    scale = e8m0_decode(scale_codes)[..., None]
    return (values * scale).reshape(*lead, in_features)


# --------------------------------------------------------------- affine8 core


def pack_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack unsigned codes into uint32 words, first code in the low bits.

    Matches MLX affine packing for bits 2, 4, and 8: ``32 // bits`` codes per
    word, least-significant code first.
    """
    if bits not in (2, 4, 8):
        raise StreamingQuantError(f"cannot pack {bits}-bit codes for MLX")
    per_word = 32 // bits
    codes = np.asarray(codes, dtype=np.uint8)
    *lead, count = codes.shape
    if count % per_word != 0:
        raise StreamingQuantError(f"last dim {count} is not a multiple of {per_word}")
    grouped = codes.reshape(*lead, count // per_word, per_word)
    words = np.zeros((*lead, count // per_word), dtype=np.uint32)
    for index in range(per_word):
        words |= grouped[..., index].astype(np.uint32) << np.uint32(bits * index)
    return words


def unpack_codes(words: np.ndarray, bits: int, out_elements: int) -> np.ndarray:
    """Inverse of :func:`pack_codes`, returning ``out_elements`` codes."""
    if bits not in (2, 4, 8):
        raise StreamingQuantError(f"cannot unpack {bits}-bit codes for MLX")
    per_word = 32 // bits
    words = np.asarray(words, dtype=np.uint32)
    mask = np.uint32((1 << bits) - 1)
    parts = [words >> np.uint32(bits * index) & mask for index in range(per_word)]
    codes = np.stack(parts, axis=-1).reshape(*words.shape[:-1], -1)
    return codes[..., :out_elements].astype(np.uint8)


def quantize_affine8(
    weight: np.ndarray, group_size: int = AFFINE8_GROUP_SIZE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize a float weight to unsigned 8-bit affine codes.

    Uses exact float32 min/max parameters so the round trip reproduces the
    stored float32 scales and biases without a second rounding error.
    Returns ``(uint8 codes, float32 scales, float32 biases)``.
    """
    weight = np.asarray(weight, dtype=np.float32)
    if weight.ndim < 2:
        raise StreamingQuantError(
            f"affine8 needs a 2-D weight, got shape {weight.shape}"
        )
    in_features = weight.shape[-1]
    if in_features % group_size != 0:
        raise StreamingQuantError(
            f"in_features {in_features} is not a multiple of group_size {group_size}"
        )
    *lead, _ = weight.shape
    n_groups = in_features // group_size
    blocks = weight.reshape(*lead, n_groups, group_size)
    maxq = np.float32(255.0)
    block_min = blocks.min(axis=-1).astype(np.float32)
    block_max = blocks.max(axis=-1).astype(np.float32)
    scale = np.where(block_max > block_min, (block_max - block_min) / maxq, 1.0).astype(
        np.float32
    )
    bias = np.where(block_max > block_min, block_min, 0.0).astype(np.float32)
    safe_scale = np.where(scale == 0.0, np.float32(1.0), scale)
    codes = np.rint((blocks - bias[..., None]) / safe_scale[..., None]).astype(np.int64)
    codes = np.clip(codes, 0, 255).astype(np.uint8)
    return codes.reshape(*lead, in_features), scale, bias


def dequantize_affine8(
    packed: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    group_size: int = AFFINE8_GROUP_SIZE,
) -> np.ndarray:
    """Dequantize packed affine8 codes back to float32."""
    packed = np.asarray(packed, dtype=np.uint32)
    scales = np.asarray(scales, dtype=np.float32)
    biases = np.asarray(biases, dtype=np.float32)
    in_features = packed.shape[-1] * (32 // AFFINE8_BITS)
    codes = unpack_codes(packed, AFFINE8_BITS, in_features)
    *lead, _ = codes.shape
    n_groups = in_features // group_size
    if scales.shape[-1] != n_groups or biases.shape[-1] != n_groups:
        raise StreamingQuantError(
            f"scale/bias group count does not match packed weight: "
            f"{scales.shape[-1]}, {biases.shape[-1]} vs {n_groups}"
        )
    values = (
        codes.astype(np.float32).reshape(*lead, n_groups, group_size)
        * scales[..., None].astype(np.float32)
        + biases[..., None].astype(np.float32)
    )
    return values.reshape(*lead, in_features)


# ------------------------------------------------------------ safetensors io


def read_header(path: Path) -> tuple[dict[str, Any], int]:
    """Read a safetensors header, returning it and the data section offset."""
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise StreamingQuantError(f"{path} is too short to be a safetensors file")
        (header_len,) = struct.unpack("<Q", raw_len)
        header = json.loads(handle.read(header_len).decode("utf-8"))
    return header, 8 + header_len


def read_tensor_bytes(
    path: Path, header: dict[str, Any], data_start: int, name: str
) -> bytes:
    info = header[name]
    start, end = info["data_offsets"]
    with path.open("rb") as handle:
        handle.seek(data_start + start)
        return handle.read(end - start)


def decode_floats(raw: bytes, dtype: str) -> np.ndarray:
    """Decode a safetensors float payload into float32."""
    if dtype == "BF16":
        words = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (words << np.uint32(16)).view(np.float32)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).astype(np.float32)
    raise StreamingQuantError(f"dtype {dtype} is not a float dtype")


def write_safetensors(
    path: Path,
    tensors: Sequence[tuple[str, str, Sequence[int], bytes]],
    metadata: dict[str, str] | None = None,
    copy_from: Path | None = None,
    copy_specs: Sequence[tuple[str, str, Sequence[int], int, int]] | None = None,
) -> int:
    """Write a safetensors file.

    ``tensors`` supplies in-memory payloads; ``copy_specs`` names tensors whose
    bytes are copied verbatim from ``copy_from`` using ``(name, start, end)``
    byte offsets, so unchanged tensors never enter memory.
    """
    header: dict[str, Any] = {}
    blobs: list[tuple[str, bytes]] = []
    copies: list[tuple[str, int, int]] = []
    offset = 0
    for name, dtype, shape, payload in tensors:
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        blobs.append((name, payload))
        offset += len(payload)
    for name, dtype, shape, start, end in copy_specs or []:
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + (end - start)],
        }
        copies.append((name, start, end))
        offset += end - start
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    padding = (8 - (len(encoded) % 8)) % 8
    encoded += b" " * padding
    with path.open("wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for name, payload in blobs:
            out.write(payload)
        if copies:
            assert copy_from is not None
            with copy_from.open("rb") as src:
                for name, start, end in copies:
                    src.seek(start)
                    remaining = end - start
                    while remaining > 0:
                        chunk = src.read(min(remaining, 1 << 22))
                        if not chunk:
                            raise StreamingQuantError(
                                f"unexpected end of file while copying {name}"
                            )
                        out.write(chunk)
                        remaining -= len(chunk)
    return offset


# ------------------------------------------------------------------ selection


def is_excluded(name: str) -> bool:
    return any(suffix in name for suffix in EXCLUDED_SUFFIXES)


def is_quantizable(name: str, group_size: int) -> tuple[bool, str]:
    """Decide whether a checkpoint tensor is a dense BF16 linear weight."""
    if is_excluded(name):
        return False, "excluded"
    if not name.endswith(".weight"):
        return False, "not a weight"
    if not any(name.endswith(suffix) for suffix in QUANTIZABLE_SUFFIXES):
        return False, "not an nn.Linear leaf"
    return True, "target"


def select_targets(
    header: dict[str, Any], group_size: int
) -> tuple[list[str], list[tuple[str, str]]]:
    """Split a shard's tensors into quantization targets and skips."""
    targets: list[str] = []
    skipped: list[tuple[str, str]] = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = info["dtype"]
        shape = list(info["shape"])
        eligible, reason = is_quantizable(name, group_size)
        if eligible and dtype not in ("BF16", "F16", "F32"):
            eligible, reason = False, f"dtype {dtype} is not float"
        if eligible and len(shape) < 2:
            eligible, reason = False, "not a matrix"
        if eligible and shape[-1] % group_size != 0:
            eligible, reason = (
                False,
                f"in_features {shape[-1]} not a multiple of {group_size}",
            )
        if eligible:
            targets.append(name)
        else:
            skipped.append((name, reason))
    return targets, skipped


# -------------------------------------------------------------- shard worker


def quantize_shard(
    source: Path,
    destination: Path,
    group_size: int,
    mode: str,
) -> dict[str, Any]:
    """Quantize one shard's dense BF16 tensors and write a replacement shard."""
    header, data_start = read_header(source)
    targets, skipped = select_targets(header, group_size)
    in_memory: list[tuple[str, str, list[int], bytes]] = []
    copies: list[tuple[str, int, int]] = []
    original_bytes = 0
    quantized_bytes = 0
    detail: list[dict[str, Any]] = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        size = end - start
        if name not in targets:
            copies.append((name, data_start + start, data_start + end))
            original_bytes += size
            continue
        raw = read_tensor_bytes(source, header, data_start, name)
        weight = decode_floats(raw, info["dtype"]).reshape(info["shape"])
        module_path = name[: -len(".weight")]
        if mode == "mxfp4":
            packed, scale_codes = quantize_mxfp4(weight, group_size)
            scale_dtype = "U8"
            scale_payload = scale_codes.astype(np.uint8).tobytes()
            scale_shape = list(scale_codes.shape)
            bias_payload: bytes | None = None
            bias_shape: list[int] | None = None
        elif mode == "affine8":
            codes, scale_codes, bias_codes = quantize_affine8(weight, group_size)
            packed = pack_codes(codes, AFFINE8_BITS)
            scale_dtype = "F32"
            scale_payload = scale_codes.astype("<f4").tobytes()
            scale_shape = list(scale_codes.shape)
            bias_payload = bias_codes.astype("<f4").tobytes()
            bias_shape = list(bias_codes.shape)
        else:
            raise StreamingQuantError(f"unsupported mode {mode}")
        packed_bytes = packed.astype("<u4").tobytes()
        scale_bytes = scale_payload
        bias_bytes = bias_payload if bias_payload is not None else b""
        in_memory.append((name, "U32", list(packed.shape), packed_bytes))
        in_memory.append((f"{module_path}.scales", scale_dtype, scale_shape, scale_bytes))
        if bias_payload is not None and bias_shape is not None:
            in_memory.append((f"{module_path}.biases", scale_dtype, bias_shape, bias_bytes))
        quantized_bytes += len(packed_bytes) + len(scale_bytes) + len(bias_bytes)
        original_bytes += size
        detail.append(
            {
                "tensor": name,
                "shape": list(info["shape"]),
                "original_bytes": size,
                "quantized_bytes": len(packed_bytes) + len(scale_bytes) + len(bias_bytes),
                "packed_shape": list(packed.shape),
                "scale_shape": scale_shape,
                "bias_shape": bias_shape,
            }
        )
    ordered: list[tuple[str, str, list[int], bytes]] = []
    copies_ordered: list[tuple[str, str, list[int], int, int]] = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        if name in targets:
            module_path = name[: -len(".weight")]
            candidates = [name, f"{module_path}.scales"]
            if mode == "affine8":
                candidates.append(f"{module_path}.biases")
            for candidate in candidates:
                for entry in in_memory:
                    if entry[0] == candidate:
                        ordered.append(entry)
        else:
            copies_ordered.append(
                (
                    name,
                    info["dtype"],
                    list(info["shape"]),
                    data_start + start,
                    data_start + end,
                )
            )
    metadata = header.get("__metadata__")
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = write_safetensors(
        destination,
        ordered,
        metadata=metadata,
        copy_from=source,
        copy_specs=copies_ordered,
    )
    return {
        "source": str(source),
        "destination": str(destination),
        "quantized_tensors": len(targets),
        "kept_tensors": len(copies_ordered),
        "original_bytes": original_bytes,
        "quantized_bytes": quantized_bytes,
        "written_bytes": total,
        "skipped": skipped,
        "detail": detail,
    }


# ------------------------------------------------------------------ artifact


def plan_targets(
    model_dir: Path, index: dict[str, Any], group_size: int
) -> dict[str, list[str]]:
    """Map shard file names to the dense tensors they hold."""
    per_shard: dict[str, list[str]] = {}
    weight_map = index["weight_map"]
    for name, shard in weight_map.items():
        per_shard.setdefault(shard, []).append(name)
    return per_shard


def project_shard(
    source: Path, targets: Iterable[str], group_size: int, mode: str
) -> dict[str, int]:
    """Project the quantized size of one shard's targets without quantizing."""
    header, _ = read_header(source)
    original = 0
    projected = 0
    for name in targets:
        info = header[name]
        numel = 1
        for dim in info["shape"]:
            numel *= dim
        original += numel * 2  # BF16 source
        if mode == "mxfp4":
            projected += numel * MXFP4_BITS // 8 + numel // group_size
        elif mode == "affine8":
            projected += numel + numel * 2 * 2 // group_size
    return {
        "original_bytes": original,
        "projected_quantized_bytes": projected,
        "projected_saved_bytes": original - projected,
    }


def artifact_bytes_per_token(model_dir: Path, index: dict[str, Any]) -> dict[str, Any]:
    """Estimate per-token weight traffic from the checkpoint inventory.

    Dense modules are read once per token. MoE experts are read top_k of
    num_experts, so only that fraction of the expert bucket counts.
    """
    config = json.loads((model_dir / "config.json").read_text())
    text = config.get("text_config", config)
    top_k = int(text.get("num_experts_per_tok", 8))
    n_experts = int(text.get("num_experts", 256))
    header_cache: dict[str, dict[str, Any]] = {}
    dense_bytes = 0
    expert_bytes = 0
    for name, shard in index["weight_map"].items():
        if shard not in header_cache:
            header_cache[shard] = read_header(model_dir / shard)[0]
        info = header_cache[shard].get(name)
        if info is None:
            continue
        size = info["data_offsets"][1] - info["data_offsets"][0]
        if "switch_mlp" in name:
            expert_bytes += size
        elif is_excluded(name):
            continue
        else:
            dense_bytes += size
    per_token_dense = dense_bytes
    per_token_experts = expert_bytes * top_k / n_experts
    total = per_token_dense + per_token_experts
    return {
        "dense_bucket_bytes": dense_bytes,
        "expert_bucket_bytes": expert_bytes,
        "top_k": top_k,
        "num_experts": n_experts,
        "per_token_dense_bytes": per_token_dense,
        "per_token_expert_bytes": per_token_experts,
        "per_token_total_bytes": total,
        "dense_share": per_token_dense / total if total else 0.0,
    }


def quantization_config(group_size: int, mode: str) -> dict[str, Any]:
    """Return the loader's global quantization config for this mode."""
    return {
        "group_size": group_size,
        "bits": AFFINE8_BITS if mode == "affine8" else MXFP4_BITS,
        "mode": mode,
    }


def run_artifact(
    model_dir: Path,
    output_dir: Path | None,
    group_size: int,
    mode: str,
    dry_run: bool,
    report_path: Path | None,
) -> dict[str, Any]:
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    traffic = artifact_bytes_per_token(model_dir, index)
    per_shard = plan_targets(model_dir, index, group_size)
    shard_reports: list[dict[str, Any]] = []
    new_weight_map: dict[str, str] = {}
    affine_modules: list[str] = []
    total_original = 0
    total_quantized = 0
    total_written = 0
    for shard in sorted(per_shard):
        source = model_dir / shard
        header, _ = read_header(source)
        targets, _ = select_targets(header, group_size)
        if not targets:
            shard_reports.append(
                {
                    "source": shard,
                    "destination": shard,
                    "quantized_tensors": 0,
                    "kept_tensors": len(per_shard[shard]),
                    "symlinked": True,
                }
            )
            for name in per_shard[shard]:
                new_weight_map[name] = shard
            continue
        if dry_run:
            size = source.stat().st_size
            projected = project_shard(source, targets, group_size, mode)
            shard_reports.append(
                {
                    "source": shard,
                    "destination": shard,
                    "quantized_tensors": len(targets),
                    "kept_tensors": len(per_shard[shard]) - len(targets),
                    "source_bytes": size,
                    "dry_run": True,
                    **projected,
                }
            )
            total_original += projected["original_bytes"]
            total_quantized += projected["projected_quantized_bytes"]
            for name in per_shard[shard]:
                new_weight_map[name] = shard
            continue
        assert output_dir is not None
        output_dir.mkdir(parents=True, exist_ok=True)
        report = quantize_shard(source, output_dir / shard, group_size, mode)
        shard_reports.append(report)
        total_original += report["original_bytes"]
        total_quantized += report["quantized_bytes"]
        total_written += report["written_bytes"]
        for name in per_shard[shard]:
            new_weight_map[name] = shard
        for detail in report["detail"]:
            module_path = detail["tensor"][: -len(".weight")]
            new_weight_map[module_path + ".scales"] = shard
            if mode == "affine8":
                new_weight_map[module_path + ".biases"] = shard
                affine_modules.append(module_path)
    summary = {
        "model_dir": str(model_dir),
        "output_dir": str(output_dir) if output_dir else None,
        "mode": mode,
        "group_size": group_size,
        "bits": AFFINE8_BITS if mode == "affine8" else MXFP4_BITS,
        "dry_run": dry_run,
        "traffic": traffic,
        "shards": shard_reports,
        "original_bytes": total_original,
        "quantized_bytes": total_quantized,
        "written_bytes": total_written,
    }
    if not dry_run and output_dir is not None:
        for shard in sorted(per_shard):
            destination = output_dir / shard
            if destination.exists():
                continue
            source = model_dir / shard
            destination.symlink_to(source)
        new_index = {
            "metadata": {
                "total_size": sum(
                    read_header(output_dir / shard)[0][name]["data_offsets"][1]
                    - read_header(output_dir / shard)[0][name]["data_offsets"][0]
                    for shard, names in per_shard.items()
                    for name in names
                    if (output_dir / shard).exists()
                ),
            },
            "weight_map": dict(sorted(new_weight_map.items())),
        }
        (output_dir / "model.safetensors.index.json").write_text(
            json.dumps(new_index, indent=4)
        )
        for src in sorted(model_dir.iterdir()):
            if src.name.startswith("model-") and src.suffix == ".safetensors":
                continue
            if src.name == "model.safetensors.index.json":
                continue
            destination = output_dir / src.name
            if destination.exists():
                continue
            if src.is_dir():
                shutil.copytree(src, destination, symlinks=True)
            else:
                shutil.copyfile(src, destination)
        config_path = model_dir / "config.json"
        config = json.loads(config_path.read_text())
        if mode == "affine8":
            base = config.get("quantization")
            if not isinstance(base, dict):
                raise StreamingQuantError(
                    f"{config_path} has no quantization config for the "
                    "already-quantized buckets"
                )
            affine_entry = quantization_config(group_size, mode)
            base.update({name: dict(affine_entry) for name in affine_modules})
            config["quantization"] = base
        else:
            config["quantization"] = quantization_config(group_size, mode)
        config["quantization_config"] = config["quantization"]
        (output_dir / "config.json").write_text(json.dumps(config, indent=4) + "\n")
    if report_path is not None:
        report_path.write_text(json.dumps(summary, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Quantize the dense BF16 bucket of a Qwen4 MoE artifact shard by shard "
            "to MXFP4, without materializing the full model."
        )
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mode", default="mxfp4", choices=("mxfp4", "affine8"))
    parser.add_argument(
        "--group-size",
        type=int,
        default=None,
        help=(
            "elements per quantization group; defaults to 32 for mxfp4 and "
            "64 for affine8"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-json", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.group_size is None:
        args.group_size = (
            AFFINE8_GROUP_SIZE if args.mode == "affine8" else MXFP4_GROUP_SIZE
        )
    bits = AFFINE8_BITS if args.mode == "affine8" else MXFP4_BITS
    if args.mode == "affine8" and args.group_size < 1:
        raise StreamingQuantError(f"invalid group size {args.group_size}")
    if not args.dry_run and args.output_dir is None:
        raise StreamingQuantError("--output-dir is required unless --dry-run is given")
    summary = run_artifact(
        args.model_dir,
        args.output_dir,
        args.group_size,
        args.mode,
        args.dry_run,
        args.report_json,
    )
    traffic = summary["traffic"]
    print(f"model_dir            : {summary['model_dir']}")
    print(f"mode                 : {summary['mode']} g{args.group_size} b{bits}")
    print(f"dry_run              : {summary['dry_run']}")
    print(
        "dense bucket         : "
        f"{traffic['dense_bucket_bytes']} bytes "
        f"({traffic['dense_bucket_bytes'] / 1e9:.4f} GB), "
        f"{traffic['dense_share'] * 100:.1f} percent of per-token traffic"
    )
    print(
        "per-token traffic    : "
        f"dense {traffic['per_token_dense_bytes']} + "
        f"experts {traffic['per_token_expert_bytes']:.0f} = "
        f"{traffic['per_token_total_bytes']:.0f} bytes"
    )
    if summary["original_bytes"]:
        saved = summary["original_bytes"] - summary["quantized_bytes"]
        print(
            "dense bytes saved    : "
            f"{saved} ({summary['original_bytes']} -> {summary['quantized_bytes']})"
        )
        traffic = summary["traffic"]
        per_token_saved = saved
        new_total = traffic["per_token_total_bytes"] - per_token_saved
        print(
            "per-token saving     : "
            f"{per_token_saved} bytes/token "
            f"({traffic['per_token_total_bytes']:.0f} -> {new_total:.0f}, "
            f"{100.0 * per_token_saved / traffic['per_token_total_bytes']:.1f} percent)"
        )
    for shard in summary["shards"]:
        if shard.get("quantized_tensors"):
            print(
                f"  {shard['source']} -> {shard['destination']}: "
                f"{shard['quantized_tensors']} quantized, "
                f"{shard['kept_tensors']} kept"
            )
    if not summary["dry_run"] and summary["output_dir"]:
        print(f"output_dir           : {summary['output_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
