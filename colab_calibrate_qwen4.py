"""Colab L4 job: calibrate Qwen4-35B-A3B affine GPTQ and publish the artifact.

Run by colab-run. The calibration package is uploaded as the source archive;
the HF token is uploaded as hf_token and deleted before exit.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tarfile

ROOT = pathlib.Path("/content")
ARCHIVE = ROOT / "mlx-gptq-mxfp"
MODEL = ROOT / "qwen4-35b"
OUT = ROOT / "calib-affine"
DATASET = ROOT / "calibration_data_v3_v5_kimi_agentic_dedup.txt"
TOKEN = ROOT / "hf_token"
REPO = "RESMP-DEV/qwen4-35b-a3b-affine-calib"


def locate_package() -> pathlib.Path:
    """Find the directory that contains the mlx_gptq package."""
    candidates = []
    if ARCHIVE.is_dir():
        candidates.append(ARCHIVE)
    if ARCHIVE.is_file():
        extract = ROOT / "mlx-gptq-src"
        with tarfile.open(ARCHIVE) as tar:
            tar.extractall(extract)
        candidates.append(extract)
    for base in candidates:
        if (base / "mlx_gptq").is_dir():
            return base
        for path in base.rglob("mlx_gptq"):
            if path.is_dir():
                return path.parent
    for path in ROOT.rglob("mlx_gptq"):
        if path.is_dir():
            return path.parent
    raise SystemExit("mlx_gptq package not found under /content")


def install_compat_tokenizer() -> None:
    """The raw snapshot's tokenizer_config sets vocab_file=null; use compat."""
    compat = MODEL / "tokenizer-compat"
    if not compat.is_dir():
        return
    for name in ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json"):
        src = compat / name
        if src.exists():
            shutil.copy2(src, MODEL / name)


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main() -> int:
    token = TOKEN.read_text(encoding="utf-8").strip()
    os.environ["HF_TOKEN"] = token
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    pkg = locate_package()
    print("package root:", pkg, flush=True)
    run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.26.0", "accelerate", "tiktoken"])
    from huggingface_hub import snapshot_download, HfApi

    snapshot_download(
        "Qwen/Qwen4-35B-A3B",
        revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
        local_dir=str(MODEL),
    )
    install_compat_tokenizer()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(pkg)
    run(
        [
            sys.executable,
            "-m",
            "mlx_gptq.calibrate",
            "--model",
            str(MODEL),
            "--output",
            str(OUT),
            "--dataset",
            str(DATASET),
            "--nsamples",
            "256",
            "--seqlen",
            "2048",
            "--batch-size",
            "1",
            "--mode",
            "affine",
            "--bits",
            "4",
            "--group-size",
            "64",
            "--devices",
            "cuda:0",
            "--vram-gb",
            "8",
            "--layers-attr",
            "model.layers",
            "--checkpoint-model-prefix",
            "model.language_model",
            "--artifact-layers-prefix",
            "model.layers",
            "--lazy-ple",
            "--trust-remote-code",
        ],
        env=env,
    )
    api = HfApi(token=token)
    api.create_repo(repo_id=REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(repo_id=REPO, repo_type="model", folder_path=str(OUT))
    print("PUBLISHED", REPO, flush=True)
    TOKEN.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
