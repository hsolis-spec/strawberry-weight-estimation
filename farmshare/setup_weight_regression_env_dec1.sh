#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

ENV_ROOT="${ROOT}/.venv_weight_regression"
PYTHON="${ENV_ROOT}/bin/python"
export PIP_CACHE_DIR="${ROOT}/.cache/pip-weight-regression"
export TMPDIR="${ROOT}/.tmp-weight-regression"
mkdir -p "${PIP_CACHE_DIR}" "${TMPDIR}"

if [[ ! -x "${PYTHON}" ]]; then
  echo "Creating isolated environment: ${ENV_ROOT}"
  python3 -m venv "${ENV_ROOT}"
fi

"${PYTHON}" -m pip install --upgrade pip setuptools wheel
"${PYTHON}" -m pip install \
  --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.5.1 torchvision==0.20.1
"${PYTHON}" -m pip install -r farmshare/requirements-weight-regression-dec1.txt

"${PYTHON}" - <<'PY'
import numpy
import pandas
import PIL
import timm
import torch
import torchvision

print("Environment ready")
print("torch", torch.__version__, "CUDA build", torch.version.cuda)
print("torchvision", torchvision.__version__)
print("timm", timm.__version__)
print("pandas", pandas.__version__, "numpy", numpy.__version__, "Pillow", PIL.__version__)
PY
