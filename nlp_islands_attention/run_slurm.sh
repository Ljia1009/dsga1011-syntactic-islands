#!/bin/bash
#SBATCH --job-name=blimp-slor
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=slor-%j.out
#SBATCH --error=slor-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# Uncomment or change the module commands for your cluster, if necessary.
# module load python/3.11 cuda
source "${VENV:-.venv}/bin/activate"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export NLTK_DATA="${NLTK_DATA:-$PWD/.cache/nltk_data}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python -u analyze.py --device cuda --local-files-only --batch-size 16 "$@"
