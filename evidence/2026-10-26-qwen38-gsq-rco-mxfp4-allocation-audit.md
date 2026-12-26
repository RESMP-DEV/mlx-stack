# Qwen3.8-27B GSQ-RCO release audit and MXFP4 RCO plan

## Claim

The public `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` release was inspected from
the live Hugging Face API and its released allocation dumps. Its "RCO" is
Riemannian Constrained Optimization over per-tensor quantization types under
an exact size budget, not an MoE-specific method, so it applies unchanged to
dense models. Our resident `Qwen3.8-27B-MLX-GPTQ-MXFP4` artifact is the
correct local base for an MLX-native RCO allocation, and MLX 0.32.4 can load
one checkpoint that mixes `mxfp4`, affine, and bf16 tensors.

## Evidence

- Model card and file list fetched live from
  `https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`; the card
  defines GSQ as Gumbel-Softmax per-coordinate scalar quantization and RCO as
  a budget-manifold search assigning one of K quant types to each of N
  tensors.
- Allocation dumps downloaded and counted:
  `tensor-allocation/Qwen3.8-27B-GSQ-RCO-IQ3_S.rco-allocation.txt` has 851
  tensors at target 3.50 bpw, mixing IQ1_M through Q4_K plus fixed F32/BF16
  state tensors; `IQ2_XS` has the same structure at 2.50 bpw.
- Base checkpoint `Qwen/Qwen3.8-27B` config fetched live: 64 layers with
  `full_attention_interval: 4`, so 48 linear-attention/GDN blocks and 16
  full-attention blocks; `hidden_size` 5120, `intermediate_size` 17408,
  vocab 248320, 27,781,427,952 BF16 parameters, ungated.
- Local artifact verified on disk: `/Users/kearm/models/Qwen3.8-27B-MLX-GPTQ-MXFP4`
  is uniform `{"group_size":32,"bits":4,"mode":"mxfp4"}`, 17 GiB, with U32
  weights plus U8 scales.
- Live MLX 0.32.4 probe (`/Users/kearm/mlx-lm/.venv/bin/python`) measured
  exact packed sizes per parameter: mxfp4 g32 0.531250, affine q4 g64 0.625,
  q6 g64 0.875, mxfp8 g32 1.031250, q8 g128 1.0625, bf16 2.0. mxfp4 stores
  `uint32` weights `[N, K/8]` and `uint8` E8M0 scales `[N, K/32]`.
- Live mixed-load probe in the same environment proved a fresh model can
  infer per-path `{mxfp4 g32, affine q6 g64}` from saved weights and accept
  the mixed weight set; `mlx_lm/utils.py:383-408` performs mode inference and
  the loader dispatches per module. Upstream test
  `mlx-lm tests/test_utils.py:294-360` already covers mixed mxfp4/mxfp8.
- Prior local baseline receipts: BF16 PPL 2.459017 versus uniform MXFP4-GPTQ
  2.499262 on the held-out agentic-coding corpus
  (`campaigns/mlx-gptq-calibration/receipts/qwen38-precision-ladder/`), and
  resident serving at 19.4 GiB MLX state with 54.19 decode tok/s
  (`evidence/2026-10-21-resident-local27-mxfp4-serving.md`).
- Read-only audits of pinned upstream trees `GSQ @ 03fc164` and `RCO @ 9a1e09c`
  under `~/.local/share/strata-tools/` are preserved at
  `~/.cache/alphaheng/agent-work/qwen38-mxfp4-rco/worker-{gsq,rco,mlx}.md`.

## Findings for an MLX-native build

1. Candidate ladder should be exact-byte priced, not nominal-bit priced:
   `mxfp4.g32`, `affine.q4.g64`, `affine.q6.g64`, `mxfp8.g32`,
   `affine.q8.g128`, and `bf16`. A single `bytes_for(shape, candidate)`
   function must be shared by the RCO cost matrix and the MLX writer.
2. The upstream RCO search needs a fork, not reuse: option identity is an
   integer bitwidth end to end, the cost is one shared vector, and the DP
   budget uses `avg_bits * resolution`. Required changes are a string
   candidate id, a per-group byte cost matrix, normalized retraction steps, a
   validity mask for per-group candidate sets, DP costs rescaled to 1 MiB
   units, and a versioned assignment JSON carrying predicted bytes per tensor.
3. MLX materialization is additive: write per-path entries into
   `config.json["quantization"]` and quantize each tensor with
   `mx.quantize(..., mode=...)`. Do not use `mlx_lm.convert
   --quant-predicate`, which rejects non-affine modes
   (`mlx_lm/convert.py:123`).
4. True GSQ-style MXFP4 refinement is viable but not on 24 GB cards: a full
   16-level Gumbel codebook needs roughly 16x the existing Int-class logit
   footprint, about 16-21 GB for one 5120-wide MLP projection set before
   optimizer state. B550's 3090 Ti pair cannot host it. Use the A100/H100 or
   Modal lane for that lane, or restrict to a delta codebook.
5. Recommended order: PTQ RCO allocation over MLX-native candidates first
   (cheap, uses the existing calibration corpus and current serving stack),
   then optional GSQ/QAT refinement of only the tensors RCO keeps at MXFP4.

## Non-claims

- No new quantized artifact was built and no accuracy claim was made for an
  RCO-mixed MLX checkpoint.
- Byte prices were measured for 2D linear shapes divisible by the group size;
  embedding packing and any fused-tensor special cases still need a writer
  test.
- The mixed-load probe covered mxfp4, affine q6, and bf16, not nvfp4, and did
  not run a full `mlx_lm.server` request.
- GSQ memory arithmetic is source-derived, not a measured 27B training run.

Recorded 2026-10-26 by Codex parent with Qoder/CCR read-only audit workers;
no files in the pinned GSQ/RCO trees were modified.
