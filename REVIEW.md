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

- A change that adds or edits a model reference (a Hub id or a local path) without a pinned commit SHA (`ORG/NAME@<40 hex>`) or, for a local path, an artifact attested with `model-hash attest`; an unpinned name resolves to whatever the branch holds today.

```openrabbit
rules:
  - id: model-ref-needs-commit-sha
    paths: ["**/*.py", "**/*.sh", "**/*.yaml", "**/*.yml", "**/*.toml", "**/*.json"]
    forbid: '(?i)^\s*(export\s+)?(model|model_id|model_path|model_name|model_dir|model_repo|base_model|repo_id|hf_repo)\s*[:=]\s*["'']?[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*["'']?\s*(#.*)?$'
    severity: medium
    message: a model reference without a pinned commit SHA (ORG/NAME@<40-hex>) resolves to whatever the branch holds today
```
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
