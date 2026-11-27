#!/bin/bash
#SBATCH --job-name=segprobe
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:25:00
#SBATCH --output=segprobe-%j.out

set -e
. /etc/profile
module purge
module load llm-r580/2026.09
source "${SEGPROBE_VENV:-$HOME/venvs/segprobe}/bin/activate"
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export HF_HUB_OFFLINE=1
exec srun python -u -m prompt_injection_probe "${@}" --offline
