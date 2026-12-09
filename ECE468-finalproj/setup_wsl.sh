#!/usr/bin/env bash
# One-time setup in WSL2 Ubuntu: fresh venv with Keras + PyTorch (CUDA),
# GPU check, and the HDF5 dataset build.
# Run from this folder:  bash setup_wsl.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
rm -rf sr/__pycache__ scripts/__pycache__

if [ ! -x .venv/bin/python ]; then
    rm -rf .venv
    python3 -m venv .venv
fi
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo "== Backend / GPU check =="
KERAS_BACKEND=torch python -c "import torch, keras; print('Keras', keras.__version__, 'backend', keras.backend.backend()); print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

if [ ! -f Data/training_pairs.h5 ] || [ ! -f Data/test_pairs.h5 ]; then
    echo "== Building HDF5 dataset from images.zip =="
    python build_bsds500_sr_pairs.py
else
    echo "== Data/ already built, skipping builder =="
fi
echo "SETUP DONE"
