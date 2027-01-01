#!/usr/bin/env bash

set -euo pipefail

VLLM_CPU_NIGHTLY_VERSION="${VLLM_CPU_NIGHTLY_VERSION:-0.35.1.dev202612160153}"

python -m pip install "numpy<2"
python -m pip install \
    "vllm-cpu-nightly==${VLLM_CPU_NIGHTLY_VERSION}" \
    "apache-tvm-ffi<0.1.13" \
    --extra-index-url https://download.pytorch.org/whl/cpu

# x86 CPU vLLM requires triton-cpu, which replaces the CUDA triton wheel pulled
# in as a dependency. Use v3.9.0rc1 instead of v3.8.0 for triton-cpu#350 so
# kernels do not emit AVX-512 instructions when the host hides AVX-512F.
TRITON_CPU_URL="${TRITON_CPU_URL:-https://github.com/triton-lang/triton-cpu/releases/download/v3.9.0rc1/triton-3.9.0+cpu-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl}"
python -m pip install --force-reinstall --no-deps "${TRITON_CPU_URL}"

# vLLM's CPU plugin looks for a distribution named "vllm" whose version
# contains "cpu"; the nightly wheel ships only vllm-cpu-nightly metadata.
python - <<'PY'
import importlib.metadata as metadata
import pathlib
import shutil

distribution = metadata.distribution("vllm-cpu-nightly")
version = distribution.version
site_root = pathlib.Path(distribution.locate_file(""))
source_name = next(
    path.parts[0]
    for path in distribution.files or ()
    if path.parts and path.parts[0].endswith(".dist-info")
)
source = site_root / source_name
target = source.with_name(f"vllm-{version}+cpu.dist-info")
if target.exists():
    shutil.rmtree(target)
shutil.copytree(source, target)

metadata_file = target / "METADATA"
content = metadata_file.read_text()
content = content.replace("Name: vllm-cpu-nightly", "Name: vllm", 1)
content = content.replace(f"Version: {version}", f"Version: {version}+cpu", 1)
metadata_file.write_text(content)

print("vLLM CPU alias:", metadata.version("vllm"))
PY

python -c "import torch, vllm; print('vllm:', vllm.__version__, 'torch:', torch.__version__)"
