#!/usr/bin/env bash
# One-time setup on Sol for reproduce.sh. Run from the repository root on a login node:
#     bash scripts/sol/setup_reproduce.sh
# 1. Creates the conda environment fow-repro with the package versions this entry was trained with
#    (Python 3.12, PyTorch 2.6.0 built for CUDA 12.4, numpy 2.2.6, safetensors 0.8.0,
#    python-chess 1.11.2, psutil 6.1.1).
# 2. Gets Stockfish 19 (scripts/get_stockfish.sh; the official binary needs a newer glibc than Sol
#    has, so it builds the same version from source, about 5 minutes).
# Safe to rerun: steps that already worked are skipped. Then submit scripts/sol/reproduce.sbatch.
set -euo pipefail
[ -f reproduce.sh ] || { echo "run this from the repository root"; exit 1; }
set +u                    # module and conda scripts use unset variables
module load mamba/latest
# "source activate" can return success without activating, so check which environment is active
activate() { source activate fow-repro > /dev/null 2>&1 || true; [[ "${CONDA_PREFIX:-}" == */fow-repro ]]; }
check() { python -c "import fow, torch, chess, numpy, safetensors, psutil" > /dev/null 2>&1; }
if ! activate; then
    echo "== creating the fow-repro environment (about 5-10 minutes)"
    mamba create -y -n fow-repro python=3.12
    activate || { echo "could not activate the new fow-repro environment"; exit 1; }
fi
if ! check; then
    pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    pip install numpy==2.2.6 safetensors==0.8.0 chess==1.11.2 psutil==6.1.1
    pip install -e ".[baseline]"
    check || { echo "the fow-repro environment is missing packages"; exit 1; }
fi
set -u
python -c "import torch, numpy, chess, safetensors; print('fow-repro: Python', __import__('sys').version.split()[0], \
'| torch', torch.__version__, '| numpy', numpy.__version__, '| chess', chess.__version__, '| safetensors', safetensors.__version__)"

bash scripts/get_stockfish.sh
mkdir -p runs
echo
echo "Setup done. From this folder:"
echo "  QUICK=1 sbatch -t 03:00:00 scripts/sol/reproduce.sbatch   # test run, output in quick/"
echo "  sbatch scripts/sol/reproduce.sbatch                        # the full pipeline"
