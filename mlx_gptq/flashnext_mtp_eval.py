"""Evaluate a Flash-Next native MTP candidate against its frozen base.

The candidate is the exact MXFP4 grid the trainer exported, so evaluation
rebuilds the effective weight from the stored E2M1 codes and E8M0 scales
rather than from the float LoRA masters.  That makes the measured numbers a
property of the artifact that would actually be served.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .flashnext_mtp import (
    MixedNativeMTPPairDataset,
    NativeMTPBank,
    NativeMTPPairDataset,
)
from .flashnext_mtp_model import FlashNextMTP
from .flashnext_mtp_train import split_banks, split_pairs
from .ggml_native import GGML_FORMATS, NativeGGMLQuantizer
from .grid import dequantize_mxfp


def load_candidate(
    model: FlashNextMTP, lora_path: Path, qat_path: Path
) -> dict[str, Any]:
    """Fold the exported LoRA into the frozen base and apply the MXFP4 grid."""
    lora = load_file(str(lora_path))
    qat = load_file(str(qat_path))
    applied = 0
    max_absolute = 0.0
    max_relative = 0.0
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if f"{name}.a" not in lora:
            continue
        device = module.weight.device
        weight_a = lora[f"{name}.a"].float().to(device)
        weight_b = lora[f"{name}.b"].float().to(device)
        scaling = float(lora[f"{name}.scaling"].float().reshape(-1)[0])
        effective = module.weight.float() + (weight_b @ weight_a) * scaling
        codes = qat[f"{name}.q"].to(device)
        scales = qat[f"{name}.scales"].to(device)
        dequantized = dequantize_mxfp(codes, scales, "mxfp4").reshape(effective.shape)
        error = (dequantized - effective).abs()
        max_absolute = max(max_absolute, error.max().item())
        max_relative = max(
            max_relative,
            (error / effective.abs().clamp_min(1e-12)).max().item(),
        )
        with torch.no_grad():
            module.weight.copy_(dequantized.to(module.weight.dtype))
        applied += 1
    if applied == 0:
        raise RuntimeError(
            "adapter matched no module: every {name}.a key was absent from the model, "
            "so the evaluation would have measured the base weights"
        )
    return {
        "applied_modules": applied,
        "adapter_tensors": len(lora),
        "qat_tensors": len(qat),
        "mxfp4_quantization_max_absolute_error": max_absolute,
        "mxfp4_quantization_max_relative_error": max_relative,
    }


def load_ggml_candidate(
    model: FlashNextMTP, ggml_path: Path, library: Path
) -> dict[str, Any]:
    """Apply a native-GGML packed candidate and its per-module format map."""
    with safe_open(str(ggml_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        artifact = {key: handle.get_tensor(key) for key in handle}
    module_formats = json.loads(metadata.get("module_formats", "{}"))
    expected_keys = {f"{name}.blocks" for name in module_formats}
    if set(artifact) != expected_keys:
        raise ValueError(
            f"GGML artifact/module-format mismatch in {ggml_path}: "
            f"tensors {sorted(artifact)} versus modules {sorted(expected_keys)}"
        )
    quantizer = NativeGGMLQuantizer(str(library))
    applied = 0
    applied_names: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        key = f"{name}.blocks"
        if key not in artifact:
            continue
        format_name = module_formats.get(name)
        if format_name not in GGML_FORMATS:
            raise ValueError(f"{key} has no valid GGML format metadata")
        dequantized = quantizer.dequantize_blocks(
            artifact[key].cpu(), GGML_FORMATS[format_name]
        )
        if tuple(dequantized.shape) != tuple(module.weight.shape):
            raise ValueError(
                f"{key} shape {tuple(dequantized.shape)} does not match "
                f"{tuple(module.weight.shape)}"
            )
        if not bool(dequantized.isfinite().all()):
            raise ValueError(f"{key} contains non-finite dequantized values")
        with torch.no_grad():
            module.weight.copy_(
                dequantized.to(module.weight.dtype).to(module.weight.device)
            )
        applied += 1
        applied_names.append(name)
    if set(applied_names) != set(module_formats):
        raise ValueError(
            "GGML artifact modules do not match the model: "
            f"applied {sorted(applied_names)}, expected {sorted(module_formats)}"
        )
    if applied == 0:
        raise ValueError(f"no GGML module blocks found in {ggml_path}")
    return {
        "candidate_source": "native_ggml",
        "requested_format": metadata.get("requested_format"),
        "applied_modules": applied,
        "artifact_tensors": len(artifact),
    }


def evaluate(
    model: FlashNextMTP,
    dataset: NativeMTPPairDataset,
    indices: list[int],
    device: str,
    dtype: torch.dtype,
) -> dict[str, float]:
    """Return the mean full-vocabulary teacher-agreement metrics."""
    model.eval()
    totals: dict[str, float] = {}
    with torch.no_grad():
        for index in indices:
            pair = dataset[index]
            residual = pair["residual"].view(1, 1, -1).to(device, dtype=dtype)
            tokens = pair["input_token"].view(1, 1).to(device)
            positions = pair["source_position"].view(1, 1).to(device)
            teacher = pair["target_logits"].unsqueeze(0).to(device)
            student = model(residual, tokens, positions=positions)[0]
            student_log_prob = torch.log_softmax(student.float(), dim=-1)
            teacher_prob = torch.softmax(teacher.float(), dim=-1)
            student_prob = torch.exp(student_log_prob)
            ce = -(teacher_prob * student_log_prob).sum(dim=-1)
            tv = 0.5 * (teacher_prob - student_prob).abs().sum(dim=-1)
            kl = (
                teacher_prob * (torch.log(teacher_prob + 1e-30) - student_log_prob)
            ).sum(dim=-1)
            values = {
                "loss_ce": float(ce),
                "loss_tv": float(tv),
                "loss_kl": float(kl),
                "top1_match": float(int(student.argmax()) == int(teacher.argmax())),
            }
            for key, value in values.items():
                totals[key] = totals.get(key, 0.0) + value
    return {key: value / len(indices) for key, value in totals.items()}


def per_pair(
    model: FlashNextMTP,
    dataset: NativeMTPPairDataset,
    indices: list[int],
    device: str,
    dtype: torch.dtype,
) -> list[dict[str, float]]:
    """Return one record per evaluated pair for paired statistics."""
    model.eval()
    records: list[dict[str, float]] = []
    with torch.no_grad():
        for index in indices:
            pair = dataset[index]
            residual = pair["residual"].view(1, 1, -1).to(device, dtype=dtype)
            tokens = pair["input_token"].view(1, 1).to(device)
            positions = pair["source_position"].view(1, 1).to(device)
            teacher = pair["target_logits"].unsqueeze(0).to(device)
            student = model(residual, tokens, positions=positions)[0]
            student_log_prob = torch.log_softmax(student.float(), dim=-1)
            teacher_prob = torch.softmax(teacher.float(), dim=-1)
            student_prob = torch.exp(student_log_prob)
            records.append(
                {
                    "bank_index": float(pair.get("bank_index", torch.tensor(0)).item()),
                    "index": float(index),
                    "source_position": float(int(pair["source_position"])),
                    "loss_ce": float(-(teacher_prob * student_log_prob).sum(dim=-1)),
                    "loss_tv": float(
                        0.5 * (teacher_prob - student_prob).abs().sum(dim=-1)
                    ),
                    "top1_match": float(int(student.argmax()) == int(teacher.argmax())),
                }
            )
    return records


def paired_test(
    base: list[dict[str, float]], candidate: list[dict[str, float]]
) -> dict[str, Any]:
    """Exact McNemar for top-1 and a paired bootstrap for the CE difference."""
    if len(base) != len(candidate):
        raise ValueError("paired records must be the same length")
    base_top = [record["top1_match"] > 0.5 for record in base]
    candidate_top = [record["top1_match"] > 0.5 for record in candidate]
    wins = sum(1 for b, c in zip(base_top, candidate_top) if c and not b)
    losses = sum(1 for b, c in zip(base_top, candidate_top) if b and not c)
    ties = len(base_top) - wins - losses
    total = wins + losses
    if total == 0:
        p_value = 1.0
    else:
        # Exact two-sided binomial test on the discordant pairs.
        k = min(wins, losses)
        cumulative = sum(_binomial_coefficient(total, i) for i in range(k + 1))
        p_value = min(1.0, 2.0 * cumulative / (2**total))
    differences = [
        candidate_record["loss_ce"] - base_record["loss_ce"]
        for base_record, candidate_record in zip(base, candidate)
    ]
    mean_difference = sum(differences) / len(differences)
    generator = torch.Generator().manual_seed(20261021)
    count = len(differences)
    samples = torch.randint(0, count, (2000, count), generator=generator)
    stacked = torch.tensor(differences)
    means = stacked[samples].mean(dim=1)
    lower = float(torch.quantile(means, 0.025))
    upper = float(torch.quantile(means, 0.975))
    return {
        "pairs": count,
        "top1_candidate_wins": wins,
        "top1_candidate_losses": losses,
        "top1_ties": ties,
        "mcnemar_exact_p_value": p_value,
        "ce_mean_difference": mean_difference,
        "ce_difference_ci95": [lower, upper],
        "ce_difference_ci95_excludes_zero": lower > 0.0 or upper < 0.0,
    }


def _binomial_coefficient(n: int, k: int) -> int:
    result = 1
    for index in range(k):
        result = result * (n - index) // (index + 1)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--bank",
        required=True,
        type=Path,
        action="append",
        help="A native MTP bank; repeat to evaluate a mixed multi-prompt set.",
    )
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--qat", type=Path)
    parser.add_argument(
        "--ggml",
        type=Path,
        help="A native-GGML packed candidate; requires --ggml-library.",
    )
    parser.add_argument(
        "--ggml-library",
        type=Path,
        help="Path to libggml-base for --ggml.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="eager")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--split",
        choices=("all", "train", "validation"),
        default="all",
        help="Mirror the trainer's split to cross-check its receipt.",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument(
        "--hold-out-banks",
        action="store_true",
        help=(
            "Hold out whole banks like the trainer's --hold-out-banks, so a "
            "validation split here is the receipt's own unseen-prompt set."
        ),
    )
    return parser


def run(arguments: argparse.Namespace) -> int:
    started = time.time()
    dtype = getattr(torch, arguments.dtype)
    if arguments.ggml and (arguments.lora or arguments.qat):
        raise ValueError("choose either --ggml or both --lora and --qat")
    if bool(arguments.lora) != bool(arguments.qat):
        raise ValueError("--lora and --qat must be supplied together")
    if bool(arguments.ggml) != bool(arguments.ggml_library):
        raise ValueError("--ggml and --ggml-library must be supplied together")
    has_candidate = bool(arguments.ggml or (arguments.lora and arguments.qat))
    banks = [NativeMTPBank(Path(path)) for path in arguments.bank]
    bank = banks[0] if len(banks) == 1 else None
    dataset: Any = (
        NativeMTPPairDataset(banks[0])
        if len(banks) == 1
        else MixedNativeMTPPairDataset(banks)
    )
    selected = (
        list(range(len(dataset)))
        if arguments.limit <= 0
        else list(range(min(arguments.limit, len(dataset))))
    )
    if arguments.split == "all":
        indices = selected
    elif arguments.hold_out_banks:
        # Mirror the trainer exactly: whole banks are held out, so a validation
        # split here is the same unseen-prompt set the receipt reports.
        counts = [len(dataset) for dataset in dataset.datasets]
        training_banks, validation_banks = split_banks(
            len(counts), arguments.validation_fraction, arguments.seed
        )
        chosen_banks = (
            training_banks if arguments.split == "train" else validation_banks
        )
        indices = [
            index
            for bank_index in chosen_banks
            for index in range(sum(counts[:bank_index]), sum(counts[: bank_index + 1]))
        ]
        if arguments.limit > 0:
            indices = indices[: arguments.limit]
    else:
        train_indices, validation_indices = split_pairs(
            len(selected),
            arguments.validation_fraction,
            arguments.seed,
            allow_empty_training=arguments.split == "validation",
        )
        chosen = train_indices if arguments.split == "train" else validation_indices
        indices = [selected[index] for index in chosen]
    model = FlashNextMTP.from_checkpoint(
        Path(arguments.checkpoint),
        device=arguments.device,
        dtype=dtype,
        attention_implementation=arguments.attention,
    )
    base = evaluate(model, dataset, indices, arguments.device, dtype)
    base_records = (
        per_pair(model, dataset, indices, arguments.device, dtype)
        if has_candidate
        else []
    )
    result: dict[str, Any] = {
        "schema_version": 1,
        "operator": "Codex",
        "device": arguments.device,
        "dtype": arguments.dtype,
        "attention": arguments.attention,
        "pairs": len(indices),
        "split": arguments.split,
        "validation_fraction": arguments.validation_fraction,
        "seed": arguments.seed,
        "bank": (
            bank.summary(hashes=True)
            if bank is not None
            else {
                "mix": True,
                "banks": [item.summary(hashes=True) for item in banks],
                "pairs_per_bank": (
                    dataset.per_bank_counts()
                    if isinstance(dataset, MixedNativeMTPPairDataset)
                    else [len(dataset)]
                ),
            }
        ),
        "base": base,
    }
    if has_candidate:
        if arguments.ggml:
            result["candidate_load"] = load_ggml_candidate(
                model, arguments.ggml, arguments.ggml_library
            )
        else:
            result["candidate_load"] = load_candidate(
                model, arguments.lora, arguments.qat
            )
        result["candidate"] = evaluate(model, dataset, indices, arguments.device, dtype)
        result["delta"] = {key: result["candidate"][key] - base[key] for key in base}
        candidate_records = per_pair(model, dataset, indices, arguments.device, dtype)
        result["paired_test"] = paired_test(base_records, candidate_records)
    result["elapsed_seconds"] = time.time() - started
    result["non_claims"] = [
        "This measures teacher-logit agreement, not live speculative acceptance.",
        "The bank is one private prompt and is not a multi-prompt corpus.",
    ]
    Path(arguments.output).write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return 0


def main() -> int:
    return run(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
