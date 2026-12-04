#!/bin/bash
# GPU job: run reproduce.sh on Sol. First run bash scripts/sol/setup_reproduce.sh once, then, from
# the repository root:
#
#     QUICK=1 sbatch -t 03:00:00 scripts/sol/reproduce.sbatch   # test run with tiny sizes, into quick/
#     sbatch scripts/sol/reproduce.sbatch                        # the full pipeline -> submission/
#
# The games are played by CPU workers (WORKERS, default 28 of the job's 32 cores) and the GPU trains.
# 16 hours is the longest a 1-GPU job can run under the class account's 960 GPU-minutes. If the job
# reaches it before "== done", submit it again: finished stages are skipped and the learning loops
# resume from their last finished round.
# Log: runs/fow-reproduce-<job id>.out
#SBATCH -J fow-reproduce
#SBATCH -q class
#SBATCH -p general            # partition and QoS names: see ASU Research Computing docs
#SBATCH -G 1
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 16:00:00
#SBATCH -o runs/%x-%j.out
set +u                        # module and conda scripts use unset variables
module load mamba/latest
source activate fow-repro > /dev/null 2>&1 || true
[[ "${CONDA_PREFIX:-}" == */fow-repro ]] || { echo "the fow-repro environment did not activate: run bash scripts/sol/setup_reproduce.sh"; exit 1; }
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f reproduce.sh ] || { echo "submit this from the repository root"; exit 1; }

python -c "import torch; assert (torch.ones(2, device='cuda') * 2).sum().item() == 4" \
    || { echo "PyTorch cannot use this node's GPU:"; nvidia-smi || true; exit 1; }
STOCKFISH=$(bash scripts/get_stockfish.sh | sed -n 's/^Stockfish is at: //p' || true)
[ -n "$STOCKFISH" ] || { echo "no working Stockfish: run bash scripts/sol/setup_reproduce.sh"; exit 1; }
export STOCKFISH DEVICE=cuda
export WORKERS=${WORKERS:-28}
# baselines/guard.py protects a shared PC (one heavy job at a time, pauses when memory is low). In a
# Slurm job the allocation already limits the job, and the guard would read the whole node's memory.
export GUARD_OFF=1
echo "$(hostname): $(nproc) cores, $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)," \
     "PyTorch $(python -c 'import torch; print(torch.__version__)'), Stockfish $STOCKFISH, $WORKERS workers, QUICK=${QUICK:-0}"
bash reproduce.sh
