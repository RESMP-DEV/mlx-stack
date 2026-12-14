"""Collection policy for hosts where PyTorch is blocked.

This machine blocks local PyTorch by policy (torch-guard), so the modules that
import ``torch`` cannot even be collected here. Erroring the whole run hides
that fact behind 23 import failures and makes the local gate useless; ignoring
them explicitly keeps the gate honest and leaves those suites to the CUDA host,
where the same files run for real.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys

_TORCH_DEPENDENT = (
    "test_capture.py",
    "test_dflash2_distill.py",
    "test_dflash2_replay.py",
    "test_dflash2_replay_fidelity.py",
    "test_export_flashnext_mtp_checkpoint.py",
    "test_export_rtn_mxfp4.py",
    "test_flashnext_mtp.py",
    "test_flashnext_mtp_eval.py",
    "test_flashnext_mtp_mixing.py",
    "test_flashnext_mtp_train.py",
    "test_flint_torch.py",
    "test_ggml_native.py",
    "test_gptq.py",
    "test_grid_and_packing.py",
    "test_lazy_ple.py",
    "test_merge_dflash2_candidate.py",
    "test_mxfp_artifacts.py",
    "test_ornith_qat.py",
    "test_prefix_mapping.py",
    "test_sequential_context.py",
    "test_triton_dynamic_conv.py",
    "test_validate_dflash2_run.py",
    "test_vram_budgets.py",
)


def _torch_is_blocked() -> bool:
    """Probe torch in a subprocess so a blocked import cannot poison this process.

    Importing torch here would leave the guard's audit hook and any partial
    module state behind, which changes how later tests behave.
    """
    if importlib.util.find_spec("torch") is None:
        return True
    try:
        probe = subprocess.run(
            [sys.executable, "-c", "import torch"],
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return probe.returncode != 0


collect_ignore_glob = (
    [] if not _torch_is_blocked() else [f"tests/{name}" for name in _TORCH_DEPENDENT]
)


def torch_blocked() -> bool:
    """True when this host cannot import torch at all."""
    return _torch_is_blocked()
