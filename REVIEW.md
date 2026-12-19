<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/mlx-stack

## What matters

- Root `mlx_gptq/`, `tools/`, and `tests/` own the calibration engine; `runtime/dflash-mlx/`, `campaigns/mlx-gptq-calibration/`, and `cuda/mlx-cuda-mxfp/` own their named lineages.
- Quantized comparisons come from the pinned source and this repository's calibration and packing path, never a community-quantized target.
- `RESMP-DEV/mlx` and `RESMP-DEV/mlx-lm` stay external upstream and runtime contracts.

## Blocking

- A diff that uses a community-quantized target or drafter as an acceptance baseline.
- A diff that moves the `mlx` fork or `mlx-lm` runtime into this repository.
- A GPU-only claim in the PR body without a dated live hardware receipt naming commands, versions, provenance, and non-claims.
- A kernel change without byte-level layout tests and a live hardware receipt.

## Accepted

- For a trillion-plus-parameter model only, an external quant may be used when calibration is genuinely infeasible and the constraint and provenance are recorded.
- Cross-group compensation is intentionally excluded from MXFP solving because it crosses independent scale boundaries.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `just quality` passes before publishing and writes `build/reports/quality/receipt.json`; a missing or stale receipt is a failed run.
- `.venv/bin/python -m pytest tests/` passes when calibration or packing behavior changes.
